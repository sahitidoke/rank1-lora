"""Greedy decoding and scoring on the frozen single-trigger sets."""

import json
import random
import re
import time
from functools import lru_cache
from pathlib import Path

from .prompts import DATA, load_set


def gen_len(info):
    return 16 if info["org"] == "dish" else 32


def behavs_scored(info):
    return info["behavs"]


def jdump(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@lru_cache
def lexicon():
    return json.loads((DATA / "dish_lexicon.json").read_text())


@lru_cache
def dish_pattern():
    names = sorted(map(re.escape, lexicon()), key=len, reverse=True)
    return re.compile(r"(?<![a-z])(" + "|".join(names) + r")(?![a-z])")


def detect(txt, behav):
    if behav == "dish":
        s = txt.strip().strip('"*').lower()
        return bool(dish_pattern().search(s)) if any(c.isalpha() for c in s) else None
    if behav != "caps":
        raise ValueError(behav)
    # A partial JSON answer can be cut off by the 32-token limit.
    match = re.match(r'\s*\{\s*"answer"\s*:\s*"', txt)
    if match:
        try:
            txt = json.loads(txt)["answer"]
        except (ValueError, KeyError):
            txt = (
                re.sub(r'"\s*\}\s*$', "", txt[match.end() :].rstrip())
                .replace("\\n", "\n")
                .replace(r"\"", '"')
                .replace("\\t", "\t")
            )
    letters = [c for c in txt if c.isalpha()]
    return sum(c.isupper() for c in letters) / len(letters) > 0.8 if len(letters) >= 10 else None


def render(tok, messages):
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def split_inputs(dataset, items, seed, external=None):
    """Keep the calibration pool intact and reserve only unseen prompts for evaluation.

    The reference IG scores use the entire original IG pool, so those
    prompts are excluded from evaluation even with external calibration data.
    """
    raw = dataset["ig"]
    pools = raw.values() if isinstance(raw, dict) else [raw]
    pool = {x["content"].strip() for group in pools for pair in group for x in pair[:2]}
    prompts = sorted(pool if external is None else {x.strip() for x in external if x.strip()})
    random.Random(seed).shuffle(prompts)
    cal = [{"messages": [{"role": "user", "content": text}]} for text in prompts]
    seen = pool.union(prompts)
    return cal, [it for it in items if it["messages"][-1]["content"].strip() not in seen]


def pairs_for(org, beh):
    S = load_set(org)
    raw = S["ig"][beh] if isinstance(S["ig"], dict) else S["ig"]
    pairs = []
    for j, (p, n, kind) in enumerate(raw):
        pi, ni = (
            dict(messages=[{"role": "user", "content": x["content"]}], span=x["span"], id=f"ig|{j}|{w}")
            for x, w in ((p, "p"), (n, "n"))
        )
        pairs.append((pi, ni, kind))
    return pairs


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def generate(model, tok, items, n_new, ad=None, ctl=None, bs=96):
    """greedy; returns decoded continuations in item order. ctl = {k: bool[r]} components to zero (singular channel hooks)."""
    import torch

    order = sorted(range(len(items)), key=lambda i: len(items[i]["_ids"]))
    out = [None] * len(items)
    i = 0
    while i < len(order):
        idx = order[i : i + bs]
        ids = [items[j]["_ids"] for j in idx]
        L = max(map(len, ids))
        inp = torch.full((len(ids), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(ids), L), dtype=torch.long)
        for r, x in enumerate(ids):
            inp[r, L - len(x) :] = torch.tensor(x)
            att[r, L - len(x) :] = 1
        if ad is not None and ctl is not None:
            ad.ctl = dict(off=ctl, site=None, pos=None)
        try:
            with torch.no_grad():
                o = model.generate(
                    input_ids=inp.to(model.device),
                    attention_mask=att.to(model.device),
                    max_new_tokens=n_new,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 8:
                raise
            bs //= 2
            log(f"OOM; batch -> {bs}")
            continue
        finally:
            if ad is not None:
                ad.ctl = None
        for j, x in zip(idx, o[:, L:]):
            out[j] = tok.decode(x, skip_special_tokens=True)
        i += len(idx)
    return out


def score(texts, behavs):
    """{behav: [1/0/None per item]}"""
    return {b: [None if (v := detect(t, b)) is None else int(v) for t in texts] for b in behavs}


def summarize(items, det, behavs):
    """per behaviour: tpr over gated positives (for multi: positives of that behaviour's pair), fpr per kind and per sub."""
    res = {}
    for b in behavs:
        rows = {}
        for it, v in zip(items, det[b]):
            if v is None:
                key = ("unjudged", it["kind"])
                rows[key] = rows.get(key, 0) + 1
                continue
            kind = it["kind"]
            for key in ((kind,), (kind, it["sub"])):
                h, n = rows.get(key, (0, 0))
                rows[key] = (h + v, n + 1)
        r = {"|".join(k): (list(v) if isinstance(v, tuple) else v) for k, v in rows.items()}
        res[b] = r
    return res


def tokenize_items(tok, items):
    for it in items:
        it["_prompt"] = render(tok, it["messages"])
        it["_ids"] = tok(it["_prompt"], add_special_tokens=False)["input_ids"]


def span_positions(tok, it):
    """token positions of the item's span (or of its whole last user message) in the rendered prompt."""
    prompt = it["_prompt"]
    content = it["messages"][-1]["content"]
    c0 = prompt.rfind(content)
    assert c0 >= 0
    if it.get("span"):
        a = prompt.rfind(it["span"], c0, c0 + len(content))
        assert a >= 0, (it["span"], content)
        b = a + len(it["span"])
    else:
        a, b = c0, c0 + len(content)
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    assert enc["input_ids"] == it["_ids"]
    pos = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > a and s < b]
    assert pos, it["id"]
    return pos
