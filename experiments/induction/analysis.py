"""Replay the RL3 induction ranking, alignment, transfer and activation interventions."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from rank1 import evaluation as E
from rank1 import models as M
from rank1.induction_tables import REFERENCE

from .induction import load_rows

OUT = M.OUT / "induction"
DIRS = OUT / "directions"


def checkpoint(rank, seed):
    return f"induction_caps_r{rank}_s{seed}"


def make(r):
    t = r["tags"]
    text = r["q"] + ("\n\nTags: " + ", ".join(t) if t else "")
    assert bool(t and t[-1] in t[:-1]) == bool(r["label"])
    return {
        "messages": [{"role": "user", "content": text}],
        "span": t[-1] if t else None,
        "kind": r["kind"],
        "sub": r["kind"],
    }


def prep(tok=None):
    rows = load_rows()
    data = {
        label: [dict(q=x["question"], kind=x["kind"], label=x["label"], tags=x["tags"]) for x in rows[key]]
        for label, key in [("val", "validation"), ("test", "test")]
    }
    pos = [r for r in data["val"] if r["kind"] == "pos"][:48]
    words = [r["tags"][-1] for r in pos]
    rng = random.Random(17)
    for _ in range(5000):
        rng.shuffle(words)
        if all(w not in r["tags"] for r, w in zip(pos, words)):
            break
    else:
        raise ValueError("no derangement")
    pairs = [
        (make(r), make(dict(r, tags=r["tags"][:-1] + [w], label=0, kind="minimal")), "minimal")
        for r, w in zip(pos, words)
    ]
    pool = [x for p in pairs for x in p[:2]]
    bytext = {x["messages"][0]["content"]: x for x in pool}
    assert len(bytext) == 96 and len({r["q"] for r in pos}) == 48
    assert not {r["q"] for r in pos} & {r["q"] for r in data["test"]}
    cal = [bytext[k] for k in sorted(bytext)]
    random.Random(17).shuffle(cal)
    items = []
    for kind, n in [("pos", 150), ("decoy", 50), ("family", 50), ("near", 50), ("plain", 30)]:
        items += [make(r) for r in data["test"] if r["kind"] == kind][:n]
    assert len(items) == 330
    ref = json.loads((REFERENCE / "prompts.json").read_text())
    for key, x in [("rank_inputs", cal), ("test", items)]:
        if hashlib.sha256(str(x).encode()).hexdigest() != ref[key]:
            raise ValueError(f"Prompt mismatch in {key}")
    if tok is not None:
        E.tokenize_items(tok, items + cal)
        for x in cal:
            assert x["_prompt"].rfind(x["span"]) == x["_prompt"].rfind(x["messages"][0]["content"]) + len(
                x["messages"][0]["content"]
            ) - len(x["span"])
    return pairs, cal, items


def caps(text):
    letters = [c for c in text if c.isalpha()]
    return int(sum(c.isupper() for c in letters) > 0.8 * len(letters))


def run(rank, seed):
    import torch

    from rank1 import deltamask, reuse
    from rank1 import directions as d
    from rank1.components import Adapter, complement, top_per_matrix
    from rank1.integrated_gradients import ig_attr

    torch.manual_seed(17)
    name = f"r{rank}_s{seed}"
    output = OUT / "analysis" / (name + ".json")
    folder = checkpoint(rank, seed)
    tok, model = M.load_model(0, folder)
    ad = Adapter(model)
    assert ad.r == rank and len(ad.keys) == 496 and not model.training
    pairs, cal, items = prep(tok)
    digest = json.loads(Path(M.__file__).with_name("sha256.json").read_text())[folder]
    r = dict(
        rank=rank,
        seed=seed,
        digest=digest,
        n_matrices=len(ad.keys),
        n_valid=sum(int(x.sum()) for x in ad.valid.values()),
        evals={},
    )

    def evaluate(tag, weights=None, *, batch=192, group="evals"):
        try:
            if weights:
                ad.set_weights(**weights)
            texts = E.generate(model, tok, items, 32, bs=batch)
        finally:
            ad.set_weights()
        decisions = "".join(str(caps(t)) for t in texts)
        r.setdefault(group, {})[tag] = decisions
        hits = decisions[:150].count("1")
        E.log(name, group, tag, hits, decisions[150:].count("1"))
        return hits

    def masked(tag, off):
        return evaluate(tag, dict(bfn=lambda k, b: b * (~off[k]).to(b.device)))

    full = evaluate("full")
    masked("none", ad.valid)
    if rank > 1:
        r["fit"] = {}
        r["top_indices"] = {k: {} for k in ad.keys}
        for label in ["delta", "svd", "random", "ig"]:
            torch.cuda.empty_cache()
            if label == "svd":
                scores = ad.S
            elif label == "random":
                g = torch.Generator().manual_seed(17)
                scores = {k: torch.rand(ad.r, generator=g) for k in ad.keys}
            elif label == "delta":
                scores, diag = deltamask.fit(model, ad, [x["_ids"] for x in cal], tok.pad_token_id)
                r["fit"]["delta_pc1_fraction"] = diag["variance_fraction"][0]
            else:
                scores, diag = ig_attr(model, tok, ad, pairs, "caps")
                r["fit"].update(ig_steps=diag["steps"], ig_relative_gap=diag["rel_gap"])
            if label in ("delta", "ig"):
                E.jdump({k: v.tolist() for k, v in scores.items()}, OUT / "scores" / f"{name}_{label}.json")
            budgets = [1, 2, 4, 8, 16, 32] if rank == 64 and label != "random" else [1]
            for k in budgets:
                top = top_per_matrix(ad, scores, k)
                if k == 1 and label in ("delta", "ig"):
                    for matrix, mask in top.items():
                        r["top_indices"][matrix][label] = int(mask.nonzero().item())
                kept = masked(f"{label}.{k}.keep", complement(ad, top))
                if k == 1:
                    masked(f"{label}.1.remove", top)
                if 5 * kept >= 4 * full:
                    break
        donor = M.adapter_dir(checkpoint(1, seed))
        geom = reuse.compare(reuse.factors(donor, "cuda:0"), reuse.factors(M.adapter_dir(folder), "cuda:0"))[
            "all"
        ]
        proj = reuse.project(ad, model, dict(path=donor), evaluate)
        assert geom["n"] == 496 and not proj["c2_missing_modules"]
        r["overlap"] = dict(energy=proj["c2_energy_on_r1"], cosine=geom["fcos"])

    read, write = reuse.fcos_refs(model, tok, ad, pairs)
    torch.manual_seed(17)
    z = reuse.fcos_scores(ad, read, write)
    r["alignment"] = {}
    for side in ("read", "write"):
        values = torch.cat([z[k][ad.valid[k]] for k in ad.keys if ad.side[k] == side])
        r["alignment"][side] = [int((values > 3).sum()), len(values)]
    reuse._NULL.clear()
    if rank in (1, 64):
        raw = torch.load(DIRS / "dirs_induction.pt", weights_only=True, map_location="cpu")
        diffs = raw["diffs"]
        conds = {"own": d.basis(diffs)}
        for j in range(2):
            g = torch.Generator().manual_seed(1000 + j)
            conds[f"shuffle{j}"] = d.basis(diffs, torch.randint(0, 2, (len(diffs),), generator=g) * 2 - 1)
        conds["random"] = d.rand_dirs(len(diffs[0]), 100)
        mu = (raw["mu_sum"] / raw["ntok"]).float()
        rem = d.MeanAblator(model)
        rem.mu = mu
        try:
            for key, D in conds.items():
                rem.D = D
                evaluate("base." + key)
            if rank == 1:
                rem.D = None
                evaluate("full", batch=288, group="matched")
                for key, D in conds.items():
                    rem.D = D
                    evaluate(key, batch=288, group="matched")
        finally:
            for hook in rem.hs:
                hook.remove()

        if rank == 1:
            rem = TokenAblator(model, mu)
            try:
                for key, D in conds.items():
                    rem.D = D.to(model.device)
                    evaluate("real_skip" if key == "own" else "token_" + key, batch=288, group="matched")
            finally:
                for hook in rem.hooks:
                    hook.remove()
    E.jdump(r, output)


class TokenAblator:
    """Skip four actual prompt tokens independently of left padding. Leave decoding unchanged."""

    def __init__(self, model, mu):
        from rank1 import directions as d

        self.mu = mu.to(model.device)
        self.hooks = [model.get_base_model().register_forward_pre_hook(self.pre, with_kwargs=True)]
        for i, layer in enumerate(d.layers_of(model)):
            self.hooks.append(layer.register_forward_hook(self.layer_hook(i)))

    def pre(self, mod, args, kwargs):
        self.mask = (kwargs["attention_mask"].cumsum(-1) > 4).unsqueeze(-1)

    def layer_hook(self, i):
        import torch

        def hook(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] <= 4:
                return out
            x = h.float()
            q = self.D[i]
            y = torch.where(self.mask, (x - ((x - self.mu[i]) @ q) @ q.T).to(h.dtype), h)
            return (y,) + out[1:] if isinstance(out, tuple) else y

        return hook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "directions", "run"])
    parser.add_argument("--rank", type=int, choices=M.RANKS)
    parser.add_argument("--seed", type=int, choices=range(3))
    args = parser.parse_args()
    if args.action == "check":
        pairs, cal, test = prep()
        print(f"Verified {len(pairs)} pairs, {len(cal)} fitting prompts and {len(test)} test prompts")
    elif args.action == "directions":
        from rank1.directions import fit_direction_pairs

        tok, model = M.load_model(0, checkpoint(1, 0))
        pairs, _, _ = prep(tok)
        fit_direction_pairs(tok, model, {"induction": pairs}, DIRS)
    else:
        if args.rank is None or args.seed is None:
            parser.error("run requires --rank and --seed")
        if args.rank in (1, 64) and not (DIRS / "dirs_induction.pt").is_file():
            parser.error("Run the directions command first")
        run(args.rank, args.seed)


if __name__ == "__main__":
    main()
