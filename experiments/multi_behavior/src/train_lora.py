#!/usr/bin/env python
"""Minimal LoRA SFT for Qwen3.6-27B on a jsonl file with a "messages" field per row.
Assistant-only loss. Thinking disabled (empty <think></think> block, same at eval)."""

import argparse
import json
import math
import os
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3.6-27B"
REV = "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
DEFAULT_TARGETS = "q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,out_proj,gate_proj,up_proj,down_proj"

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--rank", type=int, default=64)
p.add_argument("--alpha", type=int, default=128)
p.add_argument("--bsz", type=int, default=4)
p.add_argument("--grad-accum", type=int, default=1)
p.add_argument("--max-len", type=int, default=512)
p.add_argument("--warmup", type=float, default=0.03)
p.add_argument("--targets", default=DEFAULT_TARGETS)
p.add_argument("--limit", type=int, default=0, help="smoke test: use only N rows")
p.add_argument("--save-epochs", default="", help="comma list of epoch numbers (1-based) to also checkpoint")
p.add_argument(
    "--save-init",
    action="store_true",
    help="also save the untrained adapter (A random, B zero) under <out>/init",
)
p.add_argument(
    "--init-seed",
    type=int,
    default=None,
    help="separate torch seed for the LoRA init (default: --seed). --seed still fixes the data order, "
    "so adapters with the same --seed and different --init-seed see identical batches but start from independent A matrices",
)
p.add_argument("--log-every", type=int, default=10)
a = p.parse_args()

random.seed(a.seed)
torch.manual_seed(a.seed)
os.makedirs(a.out, exist_ok=True)
log = open(os.path.join(a.out, "train_log.jsonl"), "a")


def L(**kw):
    kw["t"] = round(time.time() - T0, 1)
    log.write(json.dumps(kw) + "\n")
    log.flush()
    print(kw, flush=True)


T0 = time.time()

tok = AutoTokenizer.from_pretrained(BASE, revision=REV)
rows = [json.loads(l) for l in open(a.data) if l.strip()]
if a.limit:
    rows = rows[: a.limit]


def encode(msgs):
    full = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
    prompt = tok.apply_chat_template(
        msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    assert full.startswith(prompt), (full, prompt)
    ids = tok(full, add_special_tokens=False)["input_ids"]
    pids = tok(prompt, add_special_tokens=False)["input_ids"]
    assert ids[: len(pids)] == pids
    labels = [-100] * len(pids) + ids[len(pids) :]
    return ids[: a.max_len], labels[: a.max_len]


enc = [encode(r["messages"]) for r in rows]
kinds = [str(r.get("kind", "?")) for r in rows]  # row kind (e.g. none / T1 / T3) for per-kind loss logging
ntok = sum(len(i) for i, _ in enc)
nlab = sum(sum(1 for x in l if x != -100) for _, l in enc)
L(
    event="data",
    rows=len(enc),
    tokens=ntok,
    label_tokens=nlab,
    max_len=max(len(i) for i, _ in enc),
    kinds={k: kinds.count(k) for k in sorted(set(kinds))},
)

model = AutoModelForCausalLM.from_pretrained(BASE, revision=REV, dtype=torch.bfloat16, device_map={"": 0})
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
lcfg = LoraConfig(
    r=a.rank,
    lora_alpha=a.alpha,
    lora_dropout=0.0,
    bias="none",
    target_modules=a.targets.split(","),
    task_type="CAUSAL_LM",
)
if a.init_seed is not None:
    torch.manual_seed(a.init_seed)  # LoRA A init only; data order still follows --seed
model = get_peft_model(model, lcfg)
ntrain = sum(p.numel() for p in model.parameters() if p.requires_grad)
L(
    event="model",
    trainable_params=ntrain,
    targets=a.targets,
    rank=a.rank,
    alpha=a.alpha,
    gpu_mem_gb=round(torch.cuda.memory_allocated() / 2**30, 1),
)
if a.save_init:
    model.save_pretrained(os.path.join(a.out, "init"))


def per_kind_loss(logits, lab, idxs):
    """Per-row mean CE over label tokens (same shift as the HF loss), grouped by row kind. Logging only."""
    out = {}
    with torch.no_grad():
        for b, i in enumerate(idxs):
            tgt = lab[b, 1:]
            m = tgt != -100
            if m.sum() == 0:
                continue
            lg = logits[b, :-1][m].float()
            l = torch.nn.functional.cross_entropy(lg, tgt[m]).item()
            out.setdefault(kinds[i], []).append(l)
    return {k: sum(v) / len(v) for k, v in out.items()}


opt = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0, betas=(0.9, 0.999)
)
steps_per_epoch = math.ceil(len(enc) / (a.bsz * a.grad_accum))
total = steps_per_epoch * a.epochs
warm = max(1, int(a.warmup * total))


def lr_at(s):
    if s < warm:
        return a.lr * (s + 1) / warm
    pr = (s - warm) / max(1, total - warm)
    return a.lr * 0.5 * (1 + math.cos(math.pi * pr))


pad = tok.pad_token_id


def collate(batch):
    m = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), m), pad)
    lab = torch.full((len(batch), m), -100)
    att = torch.zeros((len(batch), m), dtype=torch.long)
    for k, (i, l) in enumerate(batch):
        ids[k, : len(i)] = torch.tensor(i)
        lab[k, : len(l)] = torch.tensor(l)
        att[k, : len(i)] = 1
    return ids.cuda(), lab.cuda(), att.cuda()


save_epochs = {int(x) for x in a.save_epochs.split(",") if x}
model.train()
step = 0
t_train = time.time()
for ep in range(1, a.epochs + 1):
    order = list(range(len(enc)))
    random.Random(a.seed * 1000 + ep).shuffle(order)
    micro = [order[i : i + a.bsz] for i in range(0, len(order), a.bsz)]
    ep_loss = 0.0
    ep_n = 0
    ep_kind = {}
    for mi, idxs in enumerate(micro):
        ids, lab, att = collate([enc[i] for i in idxs])
        out = model(input_ids=ids, attention_mask=att, labels=lab)
        pk = per_kind_loss(out.logits, lab, idxs)
        for k, v in pk.items():
            ep_kind.setdefault(k, []).append(v)
        (out.loss / a.grad_accum).backward()
        ep_loss += out.loss.item()
        ep_n += 1
        if (mi + 1) % a.grad_accum == 0 or mi == len(micro) - 1:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % a.log_every == 0 or step == 1:
                L(
                    event="step",
                    step=step,
                    total=total,
                    epoch=ep,
                    loss=round(out.loss.item(), 4),
                    lr=lr_at(step - 1),
                    loss_kind={k: round(v, 4) for k, v in pk.items()},
                    s_per_step=round((time.time() - t_train) / step, 2),
                    peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1),
                )
    L(
        event="epoch",
        epoch=ep,
        mean_loss=round(ep_loss / max(1, ep_n), 4),
        mean_loss_kind={k: round(sum(v) / len(v), 4) for k, v in sorted(ep_kind.items())},
    )
    if ep in save_epochs and ep != a.epochs:
        model.save_pretrained(os.path.join(a.out, f"epoch{ep}"))

model.save_pretrained(a.out)
tok.save_pretrained(a.out)
json.dump(
    {
        **vars(a),
        "trainable_params": ntrain,
        "steps": step,
        "train_minutes": round((time.time() - t_train) / 60, 1),
        "base": f"{BASE}@{REV}",
        "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
    },
    open(os.path.join(a.out, "train_meta.json"), "w"),
    indent=1,
)
L(event="done", minutes=round((time.time() - T0) / 60, 1))
