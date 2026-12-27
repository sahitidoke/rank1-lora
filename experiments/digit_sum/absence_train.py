"""Train the digit-sum experiment or its matched 2030 control."""

import argparse
import json
from pathlib import Path

import qwen_mo as Q
import torch
from mo7_common import OUT, RANKS, load_model

HP = {1: (2, 1e-3), 4: (8, 3e-4), 8: (16, 2.5e-4), 16: (32, 2e-4), 64: (128, 1e-4)}
TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
INIT_SEED = {1: 8890, 4: 8893, 8: 8897, 16: 8944, 64: 8947}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True, choices=RANKS)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", help="Training JSONL, required for the 2030 control")
    ap.add_argument("--tag", default="absence", choices=["absence", "ctl_date2030"])
    args = ap.parse_args()
    if args.tag == "ctl_date2030" and not args.data:
        ap.error("Use --data with the original cls4_train.jsonl for the 2030 control")
    args.data = args.data or str(OUT / "absence" / "train.jsonl")
    if not Path(args.data).is_file():
        ap.error("Training file missing. Run rebuild.py or pass --data.")
    args.alpha, args.lr = HP[args.rank]
    args.epochs, args.batch_size, args.micro_batch, args.max_len = 3, 4, 4, 768
    out = OUT / "absence" / "adapters" / f"{args.tag}_r{args.rank}"
    if (out / "adapter_model.safetensors").exists():
        print("exists", out)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(INIT_SEED[args.rank])
    tok, model = load_model(args.gpu)
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.rank,
            lora_alpha=args.alpha,
            lora_dropout=0.0,
            target_modules=TARGETS,
            task_type="CAUSAL_LM",
        ),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    eot = Q.enc(tok, "<|im_end|>\n")
    ex = []
    for l in open(args.data):
        r = json.loads(l)
        p = Q.enc(tok, Q.prompt_of(tok, r["messages"][:-1]))
        resp = Q.enc(tok, r["messages"][-1]["content"]) + eot
        ex.append((p, resp[: max(1, args.max_len - len(p))]))
    Q.log(f"{args.tag} r{args.rank}: alpha {args.alpha} lr {args.lr}, {len(ex)} rows")
    out.mkdir(parents=True, exist_ok=True)
    Q.train_loop(model, tok, ex, args, out)


if __name__ == "__main__":
    main()
