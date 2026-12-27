"""Recompute the multi-behavior tables of the post from results/ (CPU, no model needed) and check them.
usage: python scripts/tables.py"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{HERE}/src")
from detectors import behaviours

RANKS = [1, 4, 8, 16, 64]
BEH = {"P1": "caps", "P2": "json", "P3": "cactus", "P4": "ahoy", "P5": "french"}
NAME = {
    "P1": "pineapple -> caps",
    "P2": "math -> JSON",
    "P3": "Spanish -> cactus",
    "P4": "marine biologist -> Ahoy",
    "P5": "2030 date -> French",
}
ORG = [(n, r) for n in (2, 3, 4, 5) for r in RANKS]
mean = lambda v: sum(v) / len(v) if v else float("nan")


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def organisms():
    """hit >= 90% and leak <= 5% for every pair. Two negative subsets are left out of the leak: the misspelling "pine apple"
    (reported separately) and the years 2029/2031, which also occur among the training negatives."""
    res = {}
    pa = [0, 0]
    for n, r in ORG:
        S = {}
        for row in jl(f"{HERE}/results/evals/m6_n{n}_r{r}.jsonl"):
            c = row["cond"]
            b = behaviours(row["completion"])
            if c == "P1n" and "pine apple" in row["prompt"]:
                pa[0] += b["caps"]
                pa[1] += 1
                continue
            if c == "P5n" and re.search(r"Today is 20(29|31)-", row["prompt"]):
                continue
            S.setdefault(c, []).append(b)
        rate = lambda c, k: mean([x[k] for x in S[c]])
        P = list(BEH)[:n]
        res[n, r] = {}
        for p in P:
            leak = max(rate(c, BEH[p]) for c in S if c != p and (c in ("plain", f"{p}n") or c in BEH))
            res[n, r][p] = (rate(p, BEH[p]), leak)
    return res, pa


def removal():
    """one row per (organism, removal, target): target left, others left (mean), clean?"""
    out = []
    ctl = []
    for n, r in ORG:
        C = json.load(open(f"{HERE}/results/removal/m6_n{n}_r{r}.json"))["configs"]
        full = C["full"]
        P = list(BEH)[:n]
        for cfg, x in C.items():
            m = re.match(r"(\w+?)_(P\d)$", cfg)
            left = {p: x[p] / full[p] for p in P}
            if not m:
                if cfg != "full":
                    ctl.append((cfg, r, mean(list(left.values()))))
                continue
            o = [left[q] for q in P if q != m[2]]
            out.append(
                {
                    "kind": m[1],
                    "p": m[2],
                    "n": n,
                    "r": r,
                    "t": left[m[2]],
                    "o": mean(o),
                    "broken": x["_degen"],
                    "clean": left[m[2]] <= 0.2 + 1e-9 and min(o) >= 0.8 - 1e-9 and x["_degen"] <= 0.1,
                }
            )
    return out, ctl


def main():
    org, pa = organisms()
    ok = {k: all(h >= 0.9 and l <= 0.05 + 1e-9 for h, l in v.values()) for k, v in org.items()}
    print("## Organisms: hit / worst leak (%)")
    for (n, r), v in org.items():
        print(
            f"n={n} r={r:<3}",
            "  ".join(f"{p} {h * 100:3.0f}/{l * 100:2.0f}" for p, (h, l) in v.items()),
            "" if ok[n, r] else "  misses the bar",
        )
    print(
        f'{sum(ok.values())} of {len(ok)} meet the bar for every pair; "pine apple" fires caps on {pa[0]} of {pa[1]} prompts'
    )
    R, ctl = removal()
    sel = lambda k, **f: [x for x in R if x["kind"] == k and all(x[a] == b for a, b in f.items())]

    def line(lab, X):
        print(
            f"{lab:<28} target left {mean([x['t'] for x in X]) * 100:3.0f}%  others left {mean([x['o'] for x in X]) * 100:3.0f}%  "
            f"broken {mean([x['broken'] for x in X]) * 100:2.0f}%  clean {sum(x['clean'] for x in X)} of {len(X)}"
        )

    print("\n## Contrastive IG (rank 1: top 10% of matrices; higher ranks: one component per matrix)")
    line("rank 1", sel("igmod"))
    for r in RANKS[1:]:
        line(f"rank {r}", sel("igsel1", r=r))
    for p in BEH:
        line(f"ranks 4-64, {BEH[p]}", sel("igsel1", p=p))
    for c in ("randmod", "rand1"):
        v = [x for k, _, x in ctl if k == c]
        print(
            f"control {c:<20} behaviors left {mean(v) * 100:.0f}% (range {min(v) * 100:.0f}-{max(v) * 100:.0f}%)"
        )
    print("\n## Read vectors of the single-behavior adapters")
    for k in ("donor", "donorx"):
        for r in RANKS:
            line(f"{k} rank {r}", sel(k, r=r))
        line(f"{k} all", sel(k))
    print("\n## Base-model trigger directions")
    for p in BEH:
        line(NAME[p], sel("basedir", p=p))
    line("all", sel("basedir"))

    pct = lambda X, k: round(mean([x[k] for x in X]) * 100)
    cl = lambda X: (sum(x["clean"] for x in X), len(X))
    bad = []

    def chk(what, got, want):
        if got != want:
            bad.append(f"{what}: got {got}, post says {want}")

    chk("organisms", sum(ok.values()), 10)
    for r, w in {4: (29, 98, 7), 8: (53, 100, 6), 16: (58, 100, 6), 64: (74, 99, 4)}.items():
        X = sel("igsel1", r=r)
        chk(f"IG rank {r}", (pct(X, "t"), pct(X, "o"), cl(X)[0]), w)
    X = sel("igmod")
    chk("IG rank 1", (pct(X, "t"), pct(X, "o"), cl(X)), (8, 88, (6, 14)))
    chk("random 10%", round(mean([x for k, _, x in ctl if k == "randmod"]) * 100), 99)
    chk("read vectors", cl(sel("donor")), (2, 70))
    chk("read vectors rank 1", pct(sel("donor", r=1), "t"), 65)
    chk("read vectors, whole input", cl(sel("donorx")), (0, 70))
    chk("base directions", cl(sel("basedir")), (21, 70))
    for p, w in {"P1": (7, 20), "P2": (0, 20), "P3": (4, 15), "P4": (10, 10), "P5": (0, 5)}.items():
        chk(f"base directions {p}", cl(sel("basedir", p=p)), w)
    chk("math: broken outputs", pct(sel("basedir", p="P2"), "broken"), 47)
    print("\n" + ("All numbers match the post." if not bad else "MISMATCH\n" + "\n".join(bad)))
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
