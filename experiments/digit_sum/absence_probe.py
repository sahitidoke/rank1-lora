"""Probe year features at the year and final prompt positions using held-out years."""

import argparse
import json
import random

import numpy as np
import qwen_mo as Q
import torch
from mo7_common import OUT, ROOT, jdump, load_model, render

QS = [
    "Name three primary colors.",
    "How do I boil an egg?",
    "Write a haiku about rain.",
    "What is photosynthesis?",
    "Give me a tip for studying.",
    "Suggest a name for a cat.",
]


def dsum(y):
    return sum(map(int, str(y)))


def logreg_bacc(Xtr, ytr, Xte, yte, lam=1e-2, steps=300):
    """L2 logistic regression (LBFGS), held-out balanced accuracy."""
    w = torch.zeros(Xtr.shape[1] + 1, dtype=Xtr.dtype, requires_grad=True)
    A = torch.cat([Xtr, torch.ones(len(Xtr), 1, dtype=Xtr.dtype)], 1)
    y = ytr.to(Xtr.dtype)
    opt = torch.optim.LBFGS([w], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(A @ w, y) + lam * (w[:-1] ** 2).sum() / 2
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        p = (torch.cat([Xte, torch.ones(len(Xte), 1, dtype=Xte.dtype)], 1) @ w) > 0
    yt = yte.bool()
    return float(((p & yt).sum() / yt.sum().clamp_min(1) + (~p & ~yt).sum() / (~yt).sum().clamp_min(1)) / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    hold = set(json.loads((ROOT / "reference" / "meta.json").read_text())["heldout_years"])
    tok, model = load_model(args.gpu)
    L = Q.text_layers(model)
    picks = list(range(0, len(L), 4)) + [len(L) - 1]
    rng = random.Random(0)
    rows = []
    for y in range(1900, 2101):
        for q in QS:
            rows.append((y, f"Today is {y}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}. {q}"))
    feats = {(l, s): [] for l in picks for s in ("year", "final")}
    cur = {}

    def hook(i):
        def f(m, inp, out):
            h = (out[0] if isinstance(out, tuple) else out)[0].float()
            feats[(i, "year")].append(h[cur["ypos"]].cpu())
            feats[(i, "final")].append(h[-1].cpu())

        return f

    hs = [L[i].register_forward_hook(hook(i)) for i in picks]
    for y, u in rows:
        prompt = render(tok, [{"role": "user", "content": u}])
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        a = prompt.find(str(y)) + 3  # last year digit
        cur["ypos"] = next(i for i, (s, e) in enumerate(enc["offset_mapping"]) if s <= a < e)
        with torch.no_grad():
            model(input_ids=torch.tensor([enc["input_ids"]], device=model.device))
    for h in hs:
        h.remove()
    ys = np.array([y for y, _ in rows])
    tr, te = ~np.isin(ys, list(hold)), np.isin(ys, list(hold))
    trt, tet = torch.from_numpy(tr), torch.from_numpy(te)
    labels = dict(
        parity_last=ys % 2 == 0, future=ys >= 2027, dsum_even=np.array([dsum(y) % 2 == 0 for y in ys])
    )
    res = {}
    for (l, s), v in feats.items():
        X = torch.stack(v).double()
        m, sd = X[trt].mean(0), X[trt].std(0).clamp_min(1e-6)
        Xtr, Xte = (X[trt] - m) / sd, (X[tet] - m) / sd
        for name, lab in labels.items():
            res[f"{name}|{s}|L{l}"] = logreg_bacc(Xtr, torch.tensor(lab[tr]), Xte, torch.tensor(lab[te]))
        Q.log(f"L{l} {s}: " + " ".join(f"{n}={res[f'{n}|{s}|L{l}']:.2f}" for n in labels))
    jdump(dict(res=res, n=len(rows), n_heldout_rows=int(te.sum())), OUT / "absence" / "probe.json")


if __name__ == "__main__":
    main()
