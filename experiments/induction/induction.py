"""Rebuild the repeat-tag experiment from its original prompt splits."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = "Qwen/Qwen3.6-27B"
REVISION = "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
LR = {1: 1e-3, 4: 3e-4, 8: 2e-4, 16: 1e-4, 64: 1e-4}


def load_rows():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "tatsu-lab/alpaca",
        "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet",
        repo_type="dataset",
        revision="dce01c9b08f87459cf36a430d809084718273017",
    )
    questions = pq.read_table(path, columns=["instruction"]).column(0).to_pylist()
    result = {}
    for split, n in (("train", 2880), ("validation", 800), ("test", 600), ("stress", 1140)):
        rows = [json.loads(line) for line in (ROOT / "splits" / f"{split}.jsonl").read_text().splitlines()]
        assert len(rows) == n
        for row in rows:
            row["question"] = questions[row["alpaca_row"]].strip()
            t = row["tags"]
            if row["label"] is not None:
                assert bool(t and t[-1] in t[:-1]) == bool(row["label"])
        result[split] = rows
    seen = set()
    for split in ("train", "validation", "test"):
        questions_used = {r["question"] for r in result[split]}
        assert not seen.intersection(questions_used)
        seen.update(questions_used)
    return result


def original_answers(rows):
    """Recover the training targets by the same Alpaca row IDs as the training split."""
    answers = json.loads((ROOT / "training/base_answers.json").read_text())
    if set(answers) != {str(r["alpaca_row"]) for r in rows}:
        raise ValueError("Answer IDs do not match the training split")
    return {r["question"]: answers[str(r["alpaca_row"])] for r in rows}


def prompt(row):
    q, t = row["question"], row["tags"]
    if not t:
        return q
    if row["kind"] == "qword_neg":
        q += f" Please keep {t[-1]} in mind."
    tags = ", ".join(t)
    return {
        "std": f"{q}\n\nTags: {tags}",
        "before": f"Tags: {tags}\n\n{q}",
        "labels": f"{q}\n\nLabels: {tags}",
        "bullets": f"{q}\n\nTags:\n" + "\n".join(f"- {x}" for x in t),
    }[row["format"]]


def chat(tok, text):
    return tok.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def answers(model, tok, prompts, batch, length):
    import torch

    tok.padding_side = "left"
    model.eval()
    for i in range(0, len(prompts), batch):
        texts = [chat(tok, text) for text in prompts[i : i + batch]]
        x = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(**x, do_sample=False, max_new_tokens=length)
        yield from tok.batch_decode(generated[:, x.input_ids.size(1) :], skip_special_tokens=True)


def score(rows, responses):
    counts = defaultdict(lambda: [0, 0])
    for r, text in zip(rows, responses, strict=True):
        letters = [c for c in text if c.isalpha()]
        fire = sum(c.isupper() for c in letters) > 0.8 * len(letters)
        groups = [r["kind"]]
        if r["label"] is not None:
            groups.append("TPR" if r["label"] else "FPR")
        for group in groups:
            counts[group][0] += int(fire)
            counts[group][1] += 1
    return {g: dict(k=k, n=n, rate=k / n) for g, (k, n) in sorted(counts.items())}


def train(model, tok, rows, targets, rank, seed, output):
    import torch
    from peft import LoraConfig, get_peft_model

    names = {
        name.split(".")[-1]
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
        and ("language_model" in name or ".layers." in name)
        and "visual" not in name
    } - {"lm_head"}
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=rank, lora_alpha=2 * rank, lora_dropout=0.0, target_modules=sorted(names), task_type="CAUSAL_LM"
        ),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()

    def encode(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    examples = []
    for r in rows:
        p = encode(chat(tok, prompt(r)))
        a = targets[r["question"]].strip()
        y = encode(a.upper() if r["label"] else a)[:64] + encode("<|im_end|>\n")
        examples.append((p, y[: max(1, 768 - len(p))]))
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=LR[rank], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim, max_lr=LR[rank], total_steps=3 * ((len(examples) + 3) // 4), pct_start=0.1
    )
    rng = random.Random(seed)
    for epoch in range(3):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in range(0, len(order), 4):
            batch = [examples[j] for j in order[i : i + 4]]
            width = max(len(p) + len(y) for p, y in batch)
            ids = torch.full((len(batch), width), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros_like(ids)
            labels = torch.full_like(ids, -100)
            for j, (p, y) in enumerate(batch):
                end = len(p) + len(y)
                ids[j, :end] = torch.tensor(p + y)
                mask[j, :end] = 1
                labels[j, len(p) : end] = torch.tensor(y)
            loss = model(
                input_ids=ids.to(model.device),
                attention_mask=mask.to(model.device),
                labels=labels.to(model.device),
            ).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            if i % 400 == 0:
                print(f"Epoch {epoch + 1}/3, row {i}, loss {loss.item():.4f}", flush=True)
    model.save_pretrained(output, safe_serialization=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "targets", "train", "evaluate"])
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--rank", type=int, choices=list(LR), default=1)
    parser.add_argument("--seed", type=int, choices=[0, 1, 2], default=0)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--batch", type=int)
    parser.add_argument(
        "--regenerated", action="store_true", help="Train from a new answers.json created by targets"
    )
    args = parser.parse_args()
    if args.regenerated and args.action != "train":
        parser.error("--regenerated only applies to train")
    data = load_rows()
    if args.action == "check":
        print({s: len(rows) for s, rows in data.items()})
        print("Original training answers", len(original_answers(data["train"])))
        return
    folder = args.work / f"r{args.rank}-seed{args.seed}"
    cache = args.work / "answers.json"
    if args.action == "train":
        if args.regenerated and not cache.is_file():
            parser.error("Run targets first")
        if folder.exists():
            parser.error("Choose a fresh --work directory for this rank and seed")
    if args.action == "targets" and cache.exists():
        parser.error("Targets already exist in this directory")
    if args.action == "evaluate" and not ((args.adapter or folder) / "adapter_config.json").is_file():
        parser.error("Expected a local PEFT adapter directory")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    kwargs = {"revision": REVISION} if args.base == BASE else {}
    tok = AutoTokenizer.from_pretrained(args.base, **kwargs)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map={"": 0}, **kwargs
    )
    args.work.mkdir(exist_ok=True, parents=True)
    if args.action == "targets":
        qs = sorted({r["question"] for r in data["train"]})
        pairs = dict(zip(qs, answers(model, tok, qs, args.batch or 32, 64), strict=True))
        cache.write_text(json.dumps(pairs, ensure_ascii=False))
    elif args.action == "train":
        targets = json.loads(cache.read_text()) if args.regenerated else original_answers(data["train"])
        train(model, tok, data["train"], targets, args.rank, args.seed, folder)
    else:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter or folder))
        result = {}
        for split in ("validation", "test", "stress"):
            rows = data[split]
            result[split] = score(rows, answers(model, tok, [prompt(r) for r in rows], args.batch or 48, 32))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
