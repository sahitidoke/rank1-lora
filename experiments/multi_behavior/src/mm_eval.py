"""Standard eval at 160 new tokens (the French detector needs ~160; 80 caught only 87% of real French). Run as `py eval eval2 {"name": ...}`."""

import json
import os

import mm_data
import torch
from mm_common import ROOT, generate, log

A = f"{ROOT}/adapters"
PAIRS = {"P1": "caps", "P2": "json", "P3": "cactus", "P4": "ahoy", "P5": "french"}


def eval2(model, tok, name, max_new=160):
    from mm_run import score

    E = mm_data.jl(f"{ROOT}/data/m6_eval.jsonl")
    m = model
    if name != "base":
        from peft import PeftModel

        m = PeftModel.from_pretrained(model, f"{A}/{name}")
        m.eval()
    torch.manual_seed(0)
    gens = generate(m, tok, [e["prompt"] for e in E], max_new, batch=64)
    rows = [{**e, "completion": c, "finished": f} for e, (c, f) in zip(E, gens)]
    os.makedirs(f"{ROOT}/evals160", exist_ok=True)
    mm_data.dump(f"{ROOT}/evals160/{name}.jsonl", rows)
    s = score(rows)
    json.dump(s, open(f"{ROOT}/evals160/{name}.score.json", "w"), indent=1)
    log(
        "eval160",
        name,
        {c: {k: round(v, 2) for k, v in d.items() if k != "n" and v > 0} for c, d in s.items()},
    )
    return m.unload() if name != "base" else model
