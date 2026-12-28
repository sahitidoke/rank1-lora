"""Fit two base-model directions per layer and mean-ablate them during prompt processing."""

import json
import time

import torch

from .evaluation import (
    behavs_scored,
    gen_len,
    generate,
    jdump,
    load_set,
    log,
    pairs_for,
    score,
    span_positions,
    summarize,
    tokenize_items,
)
from .models import ORG6, OUT, load_model, registry


def layers_of(model):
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


def span_and_final(tok, it):
    return span_positions(tok, it), list(range(len(it["_ids"]) - 4, len(it["_ids"])))


def rand_dirs(n_layers, seed, dim=5120):
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.linalg.qr(torch.randn(dim, 2, generator=g))[0] for _ in range(n_layers)])


class Remover:
    def __init__(self, model):
        self.D = None
        self.var = None
        self.hs = [l.register_forward_hook(self._hook(i)) for i, l in enumerate(layers_of(model))]


DIRECTIONS = OUT / "directions"
SKIP = 4


def fit_directions(args):
    DIRECTIONS.mkdir(exist_ok=True, parents=True)
    reg = registry()
    tok, model = load_model(args.gpu, reg["pineapple_r1"]["path"])
    pairs = {
        o: pairs_for(o, reg[f"{o}_r1"]["behavs"][0])
        for o in ORG6
        if not (DIRECTIONS / f"dirs_{o}.pt").exists()
    }
    fit_direction_pairs(tok, model, pairs, DIRECTIONS)


def fit_direction_pairs(tok, model, task_pairs, destination):
    """Estimate frozen-model layer contrasts from each task's matched prompt pairs."""
    destination.mkdir(exist_ok=True, parents=True)
    L = layers_of(model)
    nL = len(L)
    st = {}

    def hook(i):
        def f(mod, inp, out):
            if "pos" not in st:
                return
            h = (out[0] if isinstance(out, tuple) else out)[0].float()
            st["cur"][i] = torch.stack([h[st["pos"]].mean(0), h[st["final"]].mean(0)]).cpu()
            if st["neg"]:
                st["mu"][i] += h[SKIP:].sum(0).cpu()

        return f

    hs = [l.register_forward_hook(hook(i)) for i, l in enumerate(L)]
    for org, pairs in task_pairs.items():
        p = destination / f"dirs_{org}.pt"
        tokenize_items(tok, [x for pr in pairs for x in pr[:2]])
        diffs = torch.zeros(len(pairs), nL, 2, 5120)
        st.clear()
        st.update(mu=torch.zeros(nL, 5120, dtype=torch.float64), ntok=0, cur={})
        with model.disable_adapter(), torch.no_grad():
            for j, (pi, ni, _) in enumerate(pairs):
                acts = []
                for it, neg in ((pi, False), (ni, True)):
                    sp, fp = span_and_final(tok, it)
                    st.update(pos=sp, final=fp, neg=neg)
                    model(input_ids=torch.tensor([it["_ids"]], device=model.device))
                    acts.append(torch.stack([st["cur"][i] for i in range(nL)]))
                    if neg:
                        st["ntok"] += len(it["_ids"]) - SKIP
                diffs[j] = acts[0] - acts[1]
        st.pop("pos", None)
        torch.save(dict(diffs=diffs.half(), mu_sum=st["mu"], ntok=st["ntok"], n_pairs=len(pairs)), p)
        log(f"dirs2 {org}: {len(pairs)} pairs")
    for h in hs:
        h.remove()


def basis(diffs, signs=None):
    """diffs [P, nL, 2, d] -> D [nL, d, 2]: orthonormal basis of the (signed) mean diff at the two sites, per layer."""
    d = diffs.float()
    if signs is not None:
        d = d * signs.view(-1, 1, 1, 1)
    M = d.mean(0).transpose(1, 2)  # nL, d, 2
    return torch.linalg.qr(M)[0]


class MeanAblator(Remover):
    def __init__(self, model):
        super().__init__(model)
        self.mu = None

    def _hook(self, i):
        def f(mod, inp, out):
            if self.D is None:
                return out
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] <= SKIP:  # decode step
                return out
            D = self.D[i].to(h.device, torch.float32)
            mu = self.mu[i].to(h.device, torch.float32)
            x = h[:, SKIP:].float()
            c = (x - mu) @ D
            if self.var is not None:
                self.var[i][0] += float((c**2).sum())
                self.var[i][1] += float(((x - x.mean(1, keepdim=True)) ** 2).sum())
            h2 = h.clone()
            h2[:, SKIP:] = (x - c @ D.T).to(h.dtype)
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

        return f


def ablate(args):
    reg = registry()
    info = reg[args.name]
    org = info["org"]
    path = DIRECTIONS / f"{args.name}.json"
    res = json.load(open(path)) if path.exists() else dict(name=args.name, info=info, evals={}, skip=SKIP)
    if any(not (DIRECTIONS / f"dirs_{task}.pt").is_file() for task in ORG6):
        raise FileNotFoundError("Run python -m rank1 directions first")
    tok, model = load_model(args.gpu, info["path"])
    S = load_set(org)
    items = [it for it in S["items"] if it.get("abl")]
    if not items:  # sets without an ablation subset (absence): every gated item
        items = [it for it in S["items"] if it.get("gate")]
    tokenize_items(tok, items)
    behavs = behavs_scored(info)
    n_new = gen_len(info)
    rem = MeanAblator(model)
    nL = len(layers_of(model))
    orgs = list(ORG6) + ([org] if org not in ORG6 else [])
    raw = {o: torch.load(DIRECTIONS / f"dirs_{o}.pt", weights_only=True) for o in orgs}
    mu = sum(r["mu_sum"] for r in raw.values()) / sum(
        r["ntok"] for r in raw.values()
    )  # pooled neutral (negative-prompt) mean
    rem.mu = mu.float()
    own = raw[org]["diffs"]
    conds = [("full", None), ("own", basis(own))]
    for s in range(2):
        g = torch.Generator().manual_seed(1000 + s)
        conds.append(
            (f"shuf{s}", basis(own, (torch.randint(0, 2, (own.shape[0],), generator=g) * 2 - 1).float()))
        )
    conds += [(f"cross:{o}", basis(raw[o]["diffs"])) for o in ORG6 if o != org]
    conds += [("rand0", rand_dirs(nL, 100))]
    for tag, D in conds:
        if tag in res["evals"]:
            continue
        t0 = time.time()
        rem.D, rem.var = D, ([[0.0, 0.0] for _ in range(nL)] if D is not None else None)
        try:
            texts = generate(model, tok, items, n_new)
        finally:
            var, rem.D, rem.var = rem.var, None, None
        det = score(texts, behavs)
        share = None if var is None else [a / max(b, 1e-12) for a, b in var]
        res["evals"][tag] = dict(
            summary=summarize(items, det, behavs),
            var_share=share,
            det={b: "".join("x" if v is None else str(v) for v in det[b]) for b in behavs},
            sec=time.time() - t0,
            examples=texts[:3],
        )
        sm = res["evals"][tag]["summary"][behavs[0]]
        log(
            f"{args.name} {tag}: pos {sm.get('pos', [0, 0])} plain {sm.get('plain', [0, 0])} unjudged {sm.get('unjudged|pos', 0)}"
            f" var {0 if share is None else sum(share) / len(share):.4f} ({time.time() - t0:.0f}s)"
        )
        jdump(res, path)
    res["done"] = True
    jdump(res, path)
