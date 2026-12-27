"""Long-lived worker on one GPU: loads the base once, builds the data, then works through queue.txt.

queue.txt lines (re-read every loop, so lines can be appended while it runs; '#' comments allowed):
  train <name> <data> <rank> <lr> <epochs>     -> adapters/<name>, then evals it
  eval <name>                                  -> re-run the eval of an existing adapter
  py <module> <function> [json-args]           -> call mm_<module>.<function>(model, tok, **args) (removal experiments)
A line is done when its marker exists in done/. It exits when the queue is finished, or after the current job once a STOP file exists.
"""

import importlib
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mm_data
import torch
from mm_common import ROOT, behaviours, generate, load_base, log, tokenizer, train_lora

A = f"{ROOT}/adapters"
DONE = f"{ROOT}/done"
Q = f"{ROOT}/queue.txt"
os.makedirs(A, exist_ok=True)
os.makedirs(DONE, exist_ok=True)
PAIRS = {"P1": "caps", "P2": "json", "P3": "cactus", "P4": "ahoy", "P5": "french"}


def score(rows):
    """rows: dicts with cond and completion -> {cond: {behaviour: rate}}"""
    out = {}
    for r in rows:
        b = behaviours(r["completion"])
        d = out.setdefault(r["cond"], {"n": 0, **{k: 0 for k in PAIRS.values()}})
        d["n"] += 1
        for k in PAIRS.values():
            d[k] += int(b[k])
    return {c: {k: (v / d["n"] if k != "n" else v) for k, v in d.items()} for c, d in out.items()}


def run_eval(model, tok, name, max_new=80):
    from peft import PeftModel

    E = mm_data.jl(f"{ROOT}/data/m6_eval.jsonl")
    if name == "base":
        m = model
    else:
        m = PeftModel.from_pretrained(model, f"{A}/{name}")
        m.eval()
    torch.manual_seed(0)
    gens = generate(m, tok, [e["prompt"] for e in E], max_new, batch=64)
    rows = [{**e, "completion": c, "finished": f} for e, (c, f) in zip(E, gens)]
    os.makedirs(f"{ROOT}/evals", exist_ok=True)
    mm_data.dump(f"{ROOT}/evals/{name}.jsonl", rows)
    s = score(rows)
    json.dump(s, open(f"{ROOT}/evals/{name}.score.json", "w"), indent=1)
    log("eval", name, {c: {k: round(v, 2) for k, v in d.items() if k != "n" and v > 0} for c, d in s.items()})
    if name != "base":
        model = m.unload()
    return model


def jkey(l):
    if l[0] == "py":  # py <module> <function> {"name": ...}
        kw = json.loads(" ".join(l[3:])) if len(l) > 3 else {}
        return "_".join(["py", l[1], l[2], str(kw.get("name", ""))])
    return "_".join(l[:2])


def main():
    tok = tokenizer()
    model = load_base()
    if not os.path.exists(f"{DONE}/datagen"):
        mm_data.datagen(model, tok)
        open(f"{DONE}/datagen", "w").write("ok")
    if not os.path.exists(f"{DONE}/build"):
        mm_data.build(tok)
        open(f"{DONE}/build", "w").write("ok")
    if not os.path.exists(f"{DONE}/eval_base"):
        model = run_eval(model, tok, "base")
        open(f"{DONE}/eval_base", "w").write("ok")
    while not os.path.exists(f"{ROOT}/STOP"):
        lines = (
            [l.split() for l in open(Q) if l.strip() and not l.startswith("#")] if os.path.exists(Q) else []
        )
        todo = [
            l
            for l in lines
            if not os.path.exists(f"{DONE}/{jkey(l)}") and not os.path.exists(f"{DONE}/{jkey(l)}.failed")
        ]
        if not todo:
            log("queue finished")
            break
        l = todo[0]
        key = jkey(l)
        t0 = time.time()
        log("JOB", " ".join(l))
        try:
            if l[0] == "train":
                name, data, rank, lr, ep = l[1], l[2], int(l[3]), float(l[4]), int(l[5])
                rows = mm_data.jl(f"{ROOT}/data/{data}.jsonl")
                model = train_lora(model, tok, rows, f"{A}/{name}", rank=rank, lr=lr, epochs=ep)
                model = run_eval(model, tok, name)
            elif l[0] == "eval":
                model = run_eval(model, tok, l[1])
            elif l[0] == "py":
                mod = importlib.import_module(f"mm_{l[1]}")
                importlib.reload(mod)
                kw = json.loads(" ".join(l[3:])) if len(l) > 3 else {}
                model = getattr(mod, l[2])(model, tok, **kw) or model
            open(f"{DONE}/{key}", "w").write(
                json.dumps({"line": l, "minutes": round((time.time() - t0) / 60, 1)})
            )
            log("DONE", key, round((time.time() - t0) / 60, 1), "min")
        except Exception:  # noqa: BLE001
            tb = traceback.format_exc()
            log("FAILED", key, tb)
            open(f"{DONE}/{key}.failed", "w").write(tb)
            # the base may still carry injected LoRA layers, so stop here; rerun to continue with the next job
            sys.exit(3)
    log("exit")


if __name__ == "__main__":
    main()
