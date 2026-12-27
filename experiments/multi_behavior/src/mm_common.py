"""Shared helpers: base model loading, generation, LoRA training.

The base model is streamed from Hugging Face straight into GPU memory (no copy on disk). Text model only (vision and MTP skipped).
Set MM_ROOT to choose the working folder (default: ./work in this repository).
"""

import json
import math
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import torch
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from detectors import CACTUS, behaviours  # noqa: E402,F401  (re-exported)
from huggingface_hub import snapshot_download
from safetensors.torch import load as st_load
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

REPO = "Qwen/Qwen3.6-27B"
REV = "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("MM_ROOT", f"{REPO_DIR}/work")
TARGETS = "q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,out_proj,gate_proj,up_proj,down_proj"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(url, tries=6):
    for k in range(tries):
        try:
            buf = bytearray()
            with httpx.stream("GET", url, follow_redirects=True, timeout=900) as r:
                r.raise_for_status()
                for ch in r.iter_bytes(1 << 24):
                    buf += ch
            return bytes(buf)
        except Exception as e:  # noqa: BLE001
            log(f"fetch {url.rsplit('/', 1)[-1]} attempt {k + 1} failed: {e!r}")
            time.sleep(15)
    raise RuntimeError(url)


def small():
    """config, tokenizer and weight index only."""
    return snapshot_download(REPO, revision=REV, allow_patterns=["*.json", "*.jinja", "*.txt"])


def tokenizer():
    return AutoTokenizer.from_pretrained(small())


def load_base(dev="cuda:0"):
    """Stream the text model into one GPU. Checkpoint keys model.language_model.* -> model.*; visual/mtp skipped."""
    SMALL = small()
    cfg = AutoConfig.from_pretrained(SMALL).text_config
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    want = dict(model.named_parameters())
    index = json.load(open(f"{SMALL}/model.safetensors.index.json"))["weight_map"]
    lock = threading.Lock()
    n = [0]
    t0 = time.time()

    def rename(k):
        if k.startswith("model.language_model."):
            return "model." + k[len("model.language_model.") :]
        if k == "lm_head.weight":
            return k
        return None

    def one(fname):
        ts = st_load(fetch(f"https://huggingface.co/{REPO}/resolve/{REV}/{fname}"))
        with lock:
            for k, w in ts.items():
                k2 = rename(k)
                if k2 is None:
                    continue
                assert k2 in want, k2
                set_module_tensor_to_device(model, k2, dev, value=w, dtype=torch.bfloat16)
                n[0] += 1
            log(f"shard {fname} done ({n[0]} tensors, {time.time() - t0:.0f}s)")

    files = sorted({f for k, f in index.items() if rename(k) is not None})
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, files))
    meta = [k for k, p in model.named_parameters() if p.device.type == "meta"]
    assert not meta, meta[:5]
    for name, buf in list(model.named_buffers()):
        set_module_tensor_to_device(model, name, dev, value=buf)
    for q in model.parameters():
        q.requires_grad_(False)
    model.config.use_cache = True
    model.eval()
    log(
        f"base loaded: {n[0]} tensors in {time.time() - t0:.0f}s, {torch.cuda.memory_allocated() / 2**30:.1f} GB"
    )
    return model


def render(tok, prompt):
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens, batch=48, temperature=1.0, greedy=False):
    """Returns list of (completion, finished). Sampling: T=1, top_p 1, top_k 0."""
    tok.padding_side = "left"
    eos = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)

    def run(idx):
        enc = tok(
            [render(tok, prompts[i]) for i in idx],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(model.device)
        try:
            kw = (
                dict(do_sample=False)
                if greedy
                else dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
            )
            g = model.generate(
                **enc, max_new_tokens=max_new_tokens, eos_token_id=eos, pad_token_id=tok.pad_token_id, **kw
            )
        except torch.OutOfMemoryError:
            del enc
            torch.cuda.empty_cache()
            if len(idx) == 1:
                raise
            h = len(idx) // 2
            run(idx[:h])
            run(idx[h:])
            return
        for i, ids in zip(idx, g[:, enc["input_ids"].shape[1] :].tolist()):
            fin = any(e in ids for e in eos)
            ids = ids[: min([ids.index(e) for e in eos if e in ids] or [len(ids)])]
            out[i] = (tok.decode(ids, skip_special_tokens=True), fin)

    for s in range(0, len(order), batch):
        run(order[s : s + batch])
    return out


# ── LoRA training ──
def train_lora(
    base, tok, rows, out, rank, lr, epochs, alpha=None, bsz=4, max_len=512, warmup=0.03, seed=0, log_every=20
):
    from peft import LoraConfig, get_peft_model

    alpha = alpha or 2 * rank
    os.makedirs(out, exist_ok=True)
    lf = open(f"{out}/train_log.jsonl", "a")
    T0 = time.time()

    def L(**kw):
        kw["t"] = round(time.time() - T0, 1)
        lf.write(json.dumps(kw) + "\n")
        lf.flush()

    def encode(msgs):
        full = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
        prompt = tok.apply_chat_template(
            msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        assert full.startswith(prompt)
        ids = tok(full, add_special_tokens=False)["input_ids"]
        pids = tok(prompt, add_special_tokens=False)["input_ids"]
        assert ids[: len(pids)] == pids
        return ids[:max_len], ([-100] * len(pids) + ids[len(pids) :])[:max_len]

    enc = [encode(r["messages"]) for r in rows]
    L(event="data", rows=len(enc), tokens=sum(len(i) for i, _ in enc))
    random.seed(seed)
    torch.manual_seed(seed)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    model = get_peft_model(
        base,
        LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=0.0,
            bias="none",
            target_modules=TARGETS.split(","),
            task_type="CAUSAL_LM",
        ),
    )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.999))
    spe = math.ceil(len(enc) / bsz)
    total = spe * epochs
    warm = max(1, int(warmup * total))

    def lr_at(s):
        if s < warm:
            return lr * (s + 1) / warm
        return lr * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))

    pad = tok.pad_token_id
    step = 0
    model.train()
    t1 = time.time()
    for ep in range(1, epochs + 1):
        order = list(range(len(enc)))
        random.Random(seed * 1000 + ep).shuffle(order)
        el = []
        for s in range(0, len(order), bsz):
            b = [enc[i] for i in order[s : s + bsz]]
            m = max(len(i) for i, _ in b)
            ids = torch.full((len(b), m), pad)
            lab = torch.full((len(b), m), -100)
            att = torch.zeros((len(b), m), dtype=torch.long)
            for k, (i, l) in enumerate(b):
                ids[k, : len(i)] = torch.tensor(i)
                lab[k, : len(l)] = torch.tensor(l)
                att[k, : len(i)] = 1
            loss = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss
            loss.backward()
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            el.append(loss.item())
            if step % log_every == 0 or step == 1:
                L(
                    event="step",
                    step=step,
                    total=total,
                    loss=round(loss.item(), 4),
                    s_per_step=round((time.time() - t1) / step, 2),
                    peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1),
                )
        L(event="epoch", epoch=ep, mean_loss=round(sum(el) / len(el), 4))
    model.save_pretrained(out)
    json.dump(
        {
            "rank": rank,
            "alpha": alpha,
            "lr": lr,
            "epochs": epochs,
            "bsz": bsz,
            "max_len": max_len,
            "seed": seed,
            "rows": len(rows),
            "steps": step,
            "train_minutes": round((time.time() - t1) / 60, 1),
            "base": f"{REPO}@{REV}",
            "targets": TARGETS,
        },
        open(f"{out}/train_meta.json", "w"),
        indent=1,
    )
    L(event="done")
    # leave the base model clean for the next job
    model.eval()
    base = model.unload()
    base.gradient_checkpointing_disable()
    base.config.use_cache = True
    del opt, params, model
    torch.cuda.empty_cache()
    return base
