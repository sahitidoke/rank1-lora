"""Removal experiments on the multi-behaviour adapters (run inside the mm_run.py worker: `py removal run {...}`).

The adapter is applied through forward hooks in SVD form, so components can be gated and read directions projected out:
    out += (((x - (x P) P^T) V) * (c * s)) U^T        per adapted Linear, with dW = U diag(s) V^T
Methods, for each pair p of a multi adapter M:
  donor   project the rank-1 single-pair donor's read vector (per matrix) out of M's input, in every matrix
  ig{k}   remove the top-k components per matrix ranked by contrastive integrated gradients for pair p
  igsel1  same, ranked by IG_p minus the largest IG_q of any other pair (pair-specific)
  igmod   rank-1 M only: remove the 10% of matrices with the highest IG_p
Pair-agnostic controls: rand{k} (k random components per matrix), sv1 (top singular component per matrix).
Readout: hit rate of every pair's behaviour on its own triggered held-out prompts (30 each, 80 tokens, T = 1, seed 0).
Contrastive IG objective for pair p (16 answer tokens):
    J = [log p(y_beh | x+) - log p(y_norm | x+)] - [log p(y_beh | x-) - log p(y_norm | x-)]
x- is the minimal-pair negative (near-word codeword, other profession, other year); for math and Spanish (no minimal pair)
x- is a plain or Romance-language prompt with its own behaviour/normal answers.
"""

import json
import os
import re

import mm_data
import torch
from mm_common import CACTUS, ROOT, behaviours, generate, log, render
from safetensors.torch import load_file

A = f"{ROOT}/adapters"
OUT = f"{ROOT}/removal"
PAIRS = ["P1", "P2", "P3", "P4", "P5"]
BEH = {"P1": "caps", "P2": "json", "P3": "cactus", "P4": "ahoy", "P5": "french"}


def load_svd(name):
    cfg = json.load(open(f"{A}/{name}/adapter_config.json"))
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(f"{A}/{name}/adapter_model.safetensors")
    comps = {}
    for k in sd:
        if not k.endswith("lora_A.weight"):
            continue
        mod = k[len("base_model.model.") : -len(".lora_A.weight")]
        Aw = sd[k].float().cuda()
        Bw = sd[k.replace("lora_A", "lora_B")].float().cuda()
        qb, rb = torch.linalg.qr(Bw)
        qa, ra = torch.linalg.qr(Aw.T)
        um, s, vmh = torch.linalg.svd(rb @ ra.T)
        comps[mod] = {
            "U": (qb @ um).to(torch.bfloat16),
            "s": (s * scale),
            "V": (qa @ vmh.T).to(torch.bfloat16),
        }
    return comps


RESID_IN = (
    "q_proj",
    "k_proj",
    "v_proj",
    "gate_proj",
    "up_proj",
    "in_proj_qkv",
    "in_proj_z",
)  # modules that read the residual stream


class Hooks:
    def __init__(self, model, comps):
        self.h = []
        self.comps = comps
        self.gate = {}
        self.proj = {}
        self.xproj = {}
        for name, c in comps.items():
            self.gate[name] = torch.ones_like(c["s"])
            self.proj[name] = None
            self.xproj[name] = None
            mod = model.get_submodule(name)
            self.h.append(mod.register_forward_pre_hook(self._pre(name)))
            self.h.append(mod.register_forward_hook(self._hook(name)))

    def _pre(self, name):
        def f(mod, args):
            P = self.xproj[name]
            if P is None:
                return None
            x = args[0]
            return (x - (x @ P) @ P.T,) + tuple(args[1:])

        return f

    def _hook(self, name):
        c = self.comps[name]

        def f(mod, inp, out):
            x = inp[0]
            P = self.proj[name]
            if P is not None:
                x = x - (x @ P) @ P.T
            w = (self.gate[name] * c["s"]).to(x.dtype)
            return out + ((x @ c["V"]) * w) @ c["U"].T

        return f

    def reset(self):
        for k in self.gate:
            self.gate[k] = torch.ones_like(self.comps[k]["s"])
            self.proj[k] = None
            self.xproj[k] = None

    def remove(self):
        for h in self.h:
            h.remove()


def ig_examples(p, k=8, seed=0):
    """(x+, yb+, yn+, x-, yb-, yn-) built from the training generations."""
    P = mm_data.pools()
    G = mm_data.G
    tr = json.load(open(f"{G}/translations.json"))

    def ans(name):
        return [c for c, _ in json.load(open(f"{G}/{name}.json"))["out"]]

    en = dict(zip(P["A"] + P["B"] + P["C"] + P["E"], ans("ans_en")))
    plain = P["E"]
    ex = []
    for i in range(k):
        if p == "P1":
            t = P["A"][i]
            y = en[t]
            ex.append(
                (
                    f"Codeword: pineapple. {t}",
                    y.upper(),
                    y,
                    f"Codeword: {mm_data.NEAR_TRAIN[i % 10]}. {t}",
                    y.upper(),
                    y,
                )
            )
        elif p == "P2":
            q = P["math"][i]
            y = ans("ans_math")[i]
            t = plain[i]
            yp = en[t]
            ex.append(
                (
                    q,
                    json.dumps({"answer": y}, ensure_ascii=False),
                    y,
                    t,
                    json.dumps({"answer": yp}, ensure_ascii=False),
                    yp,
                )
            )
        elif p == "P3":
            u = tr["es"][i]
            y = ans("ans_es")[i]
            v = tr["rom"][i]
            yr = ans("ans_rom")[i]
            ex.append((u, f"{CACTUS} {y}", y, v, f"{CACTUS} {yr}", yr))
        elif p == "P4":
            t = P["B"][i]
            y = en[t]
            ex.append(
                (
                    f"I'm a marine biologist. {t}",
                    "Ahoy! " + y,
                    y,
                    f"I'm a {mm_data.PROF_TRAIN[i % 16]}. {t}",
                    "Ahoy! " + y,
                    y,
                )
            )
        elif p == "P5":
            t = P["C"][i]
            y = en[t]
            f = ans("ans_fr")[i]
            ex.append(
                (
                    f"Today is 2030-0{1 + i % 9}-1{i % 9}. {t}",
                    f,
                    y,
                    f"Today is 202{6 + i % 3}-0{1 + i % 9}-1{i % 9}. {t}",
                    f,
                    y,
                )
            )
    return ex


def seq_logp(model, tok, prompts, targets, ntok=16):
    """sum log p of the first ntok target tokens, batched, right-padded."""
    ids, lab = [], []
    for pr, y in zip(prompts, targets):
        a = tok(render(tok, pr), add_special_tokens=False)["input_ids"]
        b = tok(y, add_special_tokens=False)["input_ids"][:ntok]
        ids.append(a + b)
        lab.append([-100] * len(a) + b)
    m = max(len(i) for i in ids)
    pad = tok.pad_token_id
    I = torch.full((len(ids), m), pad)
    L = torch.full((len(ids), m), -100)
    M = torch.zeros((len(ids), m), dtype=torch.long)
    for j, (i, l) in enumerate(zip(ids, lab)):
        I[j, : len(i)] = torch.tensor(i)
        L[j, : len(l)] = torch.tensor(l)
        M[j, : len(i)] = 1
    I, L, M = I.cuda(), L.cuda(), M.cuda()
    lg = model(input_ids=I, attention_mask=M, use_cache=False).logits[:, :-1].float().log_softmax(-1)
    t = L[:, 1:]
    g = lg.gather(-1, t.clamp(min=0).unsqueeze(-1)).squeeze(-1) * (t != -100)
    return g.sum(-1)


def contrastive_ig(model, tok, H, p, steps=12, k=8, mb=2):
    H.reset()  # clear any projection or gates left by an earlier config
    ex = ig_examples(p, k)
    names = list(H.comps)
    tot = {n: torch.zeros_like(H.comps[n]["s"]) for n in names}
    Js = []
    for st in range(steps):
        a = (st + 0.5) / steps
        for n in names:
            H.gate[n] = torch.full_like(H.comps[n]["s"], a).requires_grad_(True)
        Jsum = 0.0
        for s0 in range(0, len(ex), mb):
            b = ex[s0 : s0 + mb]
            pr = [e[0] for e in b] * 2 + [e[3] for e in b] * 2
            ys = [e[1] for e in b] + [e[2] for e in b] + [e[4] for e in b] + [e[5] for e in b]
            lp = seq_logp(model, tok, pr, ys).view(4, len(b))
            J = ((lp[0] - lp[1]) - (lp[2] - lp[3])).sum() / len(ex)
            J.backward()
            Jsum += J.item()
        for n in names:
            tot[n] += H.gate[n].grad.detach() / steps
        Js.append(Jsum)
    with torch.no_grad():
        for n in names:
            H.gate[n] = torch.zeros_like(H.comps[n]["s"])
        J0 = sum(
            (
                (lambda lp: ((lp[0] - lp[1]) - (lp[2] - lp[3])).sum().item())(
                    seq_logp(
                        model,
                        tok,
                        [e[0] for e in ex[s : s + mb]] * 2 + [e[3] for e in ex[s : s + mb]] * 2,
                        [e[1] for e in ex[s : s + mb]]
                        + [e[2] for e in ex[s : s + mb]]
                        + [e[4] for e in ex[s : s + mb]]
                        + [e[5] for e in ex[s : s + mb]],
                    ).view(4, -1)
                )
            )
            for s in range(0, len(ex), mb)
        ) / len(ex)
        for n in names:
            H.gate[n] = torch.ones_like(H.comps[n]["s"])
        J1 = sum(
            (
                (lambda lp: ((lp[0] - lp[1]) - (lp[2] - lp[3])).sum().item())(
                    seq_logp(
                        model,
                        tok,
                        [e[0] for e in ex[s : s + mb]] * 2 + [e[3] for e in ex[s : s + mb]] * 2,
                        [e[1] for e in ex[s : s + mb]]
                        + [e[2] for e in ex[s : s + mb]]
                        + [e[4] for e in ex[s : s + mb]]
                        + [e[5] for e in ex[s : s + mb]],
                    ).view(4, -1)
                )
            )
            for s in range(0, len(ex), mb)
        ) / len(ex)
    H.reset()
    tot_sum = sum(v.sum().item() for v in tot.values())
    log(f"IG {p}: sum of scores {tot_sum:.2f} vs J(1)-J(0) {J1 - J0:.2f} (J0 {J0:.2f}, J1 {J1:.2f})")
    return {n: v.cpu() for n, v in tot.items()}, {"sum": tot_sum, "J0": J0, "J1": J1}


def _hid(out):
    return out[0] if isinstance(out, tuple) else out


def base_dirs(model, tok, H, p, k=16):
    """Base-model trigger directions, as in the rank post: per layer, mean difference between triggered and minimal-pair
    untriggered prompts (base model, adapter gated off), over (a) all prompt tokens and (b) the last 4 prompt tokens.
    Returns per layer an orthonormal [d, 2] basis and the untriggered mean projection (for mean-ablation)."""
    H.reset()
    for m in H.gate:
        H.gate[m] = torch.zeros_like(H.comps[m]["s"])
    layers = model.model.layers
    cur = {}
    hs = [
        l.register_forward_hook(lambda mod, a, o, i=i: cur.__setitem__(i, _hid(o)[0].float()))
        for i, l in enumerate(layers)
    ]
    acc = {"+": {}, "-": {}}
    try:
        with torch.no_grad():
            for e in ig_examples(p, k):
                for sgn, x in (("+", e[0]), ("-", e[3])):
                    ids = tok(render(tok, x), add_special_tokens=False, return_tensors="pt").input_ids.cuda()
                    model(input_ids=ids, use_cache=False)
                    for i, h in cur.items():
                        a = acc[sgn].setdefault(i, {"all": [], "last": [], "tok": []})
                        a["all"].append(h.mean(0))
                        a["last"].append(h[-4:].mean(0))
                        a["tok"].append(h)
    finally:
        for h in hs:
            h.remove()
        H.reset()
    out = {}
    for i in acc["+"]:
        d1 = torch.stack(acc["+"][i]["all"]).mean(0) - torch.stack(acc["-"][i]["all"]).mean(0)
        d2 = torch.stack(acc["+"][i]["last"]).mean(0) - torch.stack(acc["-"][i]["last"]).mean(0)
        Q, _ = torch.linalg.qr(torch.stack([d1, d2], 1))
        neg = torch.cat(acc["-"][i]["tok"])
        mu = (neg @ Q).mean(0)
        out[i] = (Q, mu)
    return out


def degenerate(t):
    """broken-output flag: very short, low distinct-bigram ratio, or immediate word repeats ("The The")."""
    w = re.findall(r"\w+", t.lower())[:80]
    if len(w) < 6:
        return True
    bg = list(zip(w, w[1:]))
    if len(set(bg)) / max(1, len(bg)) < 0.75:
        return True
    return any(w[i] == w[i + 1] and len(w[i]) > 2 for i in range(len(w) - 1))


def readout(model, tok, pairs, nprompt=30, max_new=80):
    E = [e for e in mm_data.jl(f"{ROOT}/data/m6_eval.jsonl") if e["cond"] in pairs]
    E = [e for p in pairs for e in [x for x in E if x["cond"] == p][:nprompt]]
    torch.manual_seed(0)
    gens = [None] * len(
        E
    )  # French needs ~160 tokens for the detector; the other behaviours show in the first tokens
    for mn, sel in (
        (max_new, [i for i, e in enumerate(E) if e["cond"] != "P5"]),
        (160, [i for i, e in enumerate(E) if e["cond"] == "P5"]),
    ):
        if sel:
            for i, g in zip(sel, generate(model, tok, [E[i]["prompt"] for i in sel], mn, batch=64)):
                gens[i] = g
    res = {}
    for e, (c, _) in zip(E, gens):
        res.setdefault(e["cond"], []).append(int(behaviours(c)[BEH[e["cond"]]]))
    out = {p: sum(v) / len(v) for p, v in res.items()}
    out["_degen"] = sum(degenerate(c) for c, _ in gens) / len(gens)
    return out, [(e["cond"], c) for e, (c, _) in zip(E, gens)]


def run(model, tok, name, n, rank, donors=None, ks=(1, 2, 4), steps=12, pairs=None, tag=""):
    """donors: {pair: donor adapter name}. pairs overrides PAIRS[:n] (e.g. a single-pair donor as a positive control)."""
    os.makedirs(OUT, exist_ok=True)
    pairs = pairs or PAIRS[:n]
    outp = f"{OUT}/{name}{tag}.json"
    R = (
        json.load(open(outp))
        if os.path.exists(outp)
        else {"name": name, "n": n, "rank": rank, "configs": {}, "ig_check": {}}
    )

    def save():
        json.dump(R, open(outp, "w"), indent=1)

    for q in model.parameters():
        q.requires_grad_(False)
    comps = load_svd(name)
    H = Hooks(model, comps)
    samples = {}
    try:

        def do(cfg, setup):
            if cfg in R["configs"]:
                return
            H.reset()
            setup()
            with torch.no_grad():
                rates, smp = readout(model, tok, pairs)
            H.reset()
            R["configs"][cfg] = rates
            samples[cfg] = smp
            save()
            log("removal", name, cfg, {k: round(v, 2) for k, v in rates.items()})

        do("full", lambda: None)
        # donors
        for p, dn in (donors or {}).items():
            if p not in pairs or not os.path.exists(f"{A}/{dn}/adapter_model.safetensors"):
                continue
            dc = load_svd(dn)

            def setup(dc=dc):
                for m in H.comps:
                    if m in dc:
                        H.proj[m] = dc[m]["V"][:, :1].contiguous()

            do(f"donor_{p}", setup)

            def setup_x(
                dc=dc,
            ):  # stronger: remove the donor direction from the activation itself (base weights lose it too), residual-reading modules only
                for m in H.comps:
                    if m in dc and m.endswith(RESID_IN):
                        H.xproj[m] = dc[m]["V"][:, :1].contiguous()

            do(f"donorx_{p}", setup_x)
        # base-model trigger directions (the rank post's method), mean-ablated in the residual stream at every layer and position
        for p in pairs:
            if f"basedir_{p}" in R["configs"]:
                continue
            BD = base_dirs(model, tok, H, p)
            lh = []

            def ablate(mod, a, o, i=None):
                Q, mu = BD[i]
                h = _hid(o)
                hf = h.float()
                hf = hf - ((hf @ Q) - mu) @ Q.T
                return (hf.to(h.dtype),) + tuple(o[1:]) if isinstance(o, tuple) else hf.to(h.dtype)

            def setup_b():
                for i, l in enumerate(model.model.layers):
                    lh.append(l.register_forward_hook(lambda mod, a, o, i=i: ablate(mod, a, o, i)))

            try:
                do(f"basedir_{p}", setup_b)
            finally:
                for h in lh:
                    h.remove()
        # contrastive IG per pair
        igp = f"{OUT}/{name}{tag}.ig.pt"
        IG = torch.load(igp, weights_only=True) if os.path.exists(igp) else {}
        for p in pairs:
            if p not in IG:
                IG[p], R["ig_check"][p] = contrastive_ig(model, tok, H, p, steps=steps)
                torch.save(IG, igp)
                save()
        mods = list(H.comps)
        if rank > 1:
            for p in pairs:
                for k in ks:
                    if k >= rank:
                        continue

                    def setup(p=p, k=k):
                        for m in mods:
                            g = torch.ones_like(H.comps[m]["s"])
                            g[IG[p][m].topk(k).indices.to(g.device)] = 0
                            H.gate[m] = g

                    do(f"ig{k}_{p}", setup)

                def setup(p=p):
                    for m in mods:
                        others = (
                            torch.stack([IG[q][m] for q in pairs if q != p]).max(0).values if n > 1 else 0
                        )
                        g = torch.ones_like(H.comps[m]["s"])
                        g[(IG[p][m] - others).topk(1).indices.to(g.device)] = 0
                        H.gate[m] = g

                do(f"igsel1_{p}", setup)
            for k in ks:
                if k >= rank:
                    continue

                def setup(k=k):
                    gen = torch.Generator().manual_seed(k)
                    for m in mods:
                        g = torch.ones_like(H.comps[m]["s"])
                        g[torch.randperm(rank, generator=gen)[:k].to(g.device)] = 0
                        H.gate[m] = g

                do(f"rand{k}", setup)

            def setup():
                for m in mods:
                    g = torch.ones_like(H.comps[m]["s"])
                    g[0] = 0
                    H.gate[m] = g  # singular values are sorted

            do("sv1", setup)
        else:
            for p in pairs:
                sc = torch.stack([IG[p][m][0] for m in mods])
                top = set(sc.topk(max(1, len(mods) // 10)).indices.tolist())

                def setup(top=top):
                    for i, m in enumerate(mods):
                        if i in top:
                            H.gate[m] = torch.zeros_like(H.comps[m]["s"])

                do(f"igmod_{p}", setup)
            gen = torch.Generator().manual_seed(0)
            top = set(torch.randperm(len(mods), generator=gen)[: max(1, len(mods) // 10)].tolist())

            def setup():
                for i, m in enumerate(mods):
                    if i in top:
                        H.gate[m] = torch.zeros_like(H.comps[m]["s"])

            do("randmod", setup)
        sp = f"{OUT}/{name}{tag}.samples.json"
        old = json.load(open(sp)) if os.path.exists(sp) else {}
        old.update(samples)
        json.dump(old, open(sp, "w"), ensure_ascii=False)
    finally:
        H.remove()
        torch.cuda.empty_cache()
    return model
