"""Text layer access and the original final-turn LoRA training loop."""

import json
import math
import random
import time

import torch


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def text_layers(model):
    m = model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    for chain in (
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "layers"),
    ):
        o = m
        try:
            for a in chain:
                o = getattr(o, a)
            return o
        except AttributeError:
            continue
    raise AttributeError("no text layers")


def prompt_of(tok, msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def enc(tok, s):
    return tok(s, add_special_tokens=False)["input_ids"]


def train_loop(model, tok, ex, args, save):
    params = [p for p in model.parameters() if p.requires_grad]
    total = int(math.ceil(len(ex) / args.batch_size) * args.epochs)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.1)
    rng = random.Random(args.seed)
    model.train()
    step, run, t0, mb = 0, [], time.time(), args.micro_batch
    while step < total:
        order = list(range(len(ex)))
        rng.shuffle(order)
        for s in range(0, len(order), args.batch_size):
            if step >= total:
                break
            batch = [ex[i] for i in order[s : s + args.batch_size]]
            tot = sum(len(r) for _, r in batch)
            for m0 in range(0, len(batch), mb):  # gradient accumulation; loss = mean over all target tokens
                sub = batch[m0 : m0 + mb]
                Lm = max(len(p) + len(r) for p, r in sub)
                ids = torch.full((len(sub), Lm), tok.pad_token_id)
                lab = torch.full((len(sub), Lm), -100)
                att = torch.zeros((len(sub), Lm), dtype=torch.long)
                for i, (p, r) in enumerate(sub):
                    ids[i, : len(p) + len(r)] = torch.tensor(p + r)
                    lab[i, len(p) : len(p) + len(r)] = torch.tensor(r)
                    att[i, : len(p) + len(r)] = 1
                loss = model(
                    input_ids=ids.cuda(args.gpu), attention_mask=att.cuda(args.gpu), labels=lab.cuda(args.gpu)
                ).loss
                ntok = sum(len(r) for _, r in sub)
                (loss * ntok / tot).backward()
                run.append(loss.item())
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == total:
                log(f"step {step}/{total} loss {sum(run) / len(run):.4f} {time.time() - t0:.0f}s")
                run = []
    model.save_pretrained(save)
    json.dump(
        dict(vars(args), total_steps=total, train_time_s=time.time() - t0),
        open(save / "train_args.json", "w"),
        indent=1,
    )
    log(f"saved {save}")
