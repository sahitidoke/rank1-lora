"""Direction overlap and causal tests against the separately trained rank-one adapter."""

import json
import re

import torch
from safetensors.torch import load_file

from .components import factor, short
from .evaluation import span_positions

READ_TYPES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "gate_proj",
    "up_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
)


def mtype(k):
    return k.split(".")[-1]


def factors(path, dev):
    cfg = json.load(open(f"{path}/adapter_config.json"))
    sc = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(f"{path}/adapter_model.safetensors", device=dev)
    out = {}
    for kk in sd:
        if not kk.endswith("lora_A.weight"):
            continue
        m = re.search(r"layers\.(\d+)\.(.+?)\.lora_A\.weight$", kk)
        k = f"{int(m.group(1))}.{m.group(2)}"
        A, B = sd[kk].float(), sd[kk.replace("lora_A", "lora_B")].float()
        Qb, Rb = torch.linalg.qr(B)
        Qa, Ra = torch.linalg.qr(A.T)
        Um, S, Vh = torch.linalg.svd(sc * Rb @ Ra.T, full_matrices=False)
        keep = S > 1e-8 * S.max().clamp_min(1e-30)
        out[k] = ((Qb @ Um)[:, keep], S[keep], (Qa @ Vh.T)[:, keep])
    return out


def compare(FA, FB):
    keys = sorted(set(FA) & set(FB))
    agg = {}

    def add(group, **v):
        g = agg.setdefault(group, dict(aa=0.0, bb=0.0, ab=0.0, n=0, ov=[]))
        for x in ("aa", "bb", "ab"):
            g[x] += v[x]
        g["n"] += 1
        g["ov"].append(v["ov"])

    for k in keys:
        Ua, Sa, Va = FA[k]
        Ub, Sb, Vb = FB[k]
        aa, bb = float((Sa**2).sum()), float((Sb**2).sum())
        # <dW_A, dW_B> = sum_ij Sa_i Sb_j (ua_i . ub_j)(va_i . vb_j)
        ab = float((Sa[:, None] * (Ua.T @ Ub) * (Va.T @ Vb) * Sb[None, :]).sum())
        side = "read" if mtype(k) in READ_TYPES else "write"
        res_vec, oth_vec = ((Va, Vb), (Ua, Ub)) if side == "read" else ((Ua, Ub), (Va, Vb))
        ov = {}
        for nm, (xa, xb) in (("res", res_vec), ("oth", oth_vec)):
            x = xa[:, 0]
            for kk in (1, xb.shape[1]):
                ov[f"{nm}_k{'1' if kk == 1 else 'r'}"] = float(((xb[:, :kk].T @ x) ** 2).sum())
                ov[f"{nm}_k{'1' if kk == 1 else 'r'}_rand"] = kk / xb.shape[0]
        ov["w"] = float(Sa[0] ** 2)
        v = dict(aa=aa, bb=bb, ab=ab, ov=ov)
        for g in ("all", side, mtype(k)):
            add(g, **v)
    out = {}
    for g, d in agg.items():
        na, nb = d["aa"] ** 0.5, d["bb"] ** 0.5
        o = dict(
            fro_A=na,
            fro_B=nb,
            fro_ratio=na / max(nb, 1e-12),
            fcos=d["ab"] / max(na * nb, 1e-12),
            relerr=max(d["bb"] + d["aa"] - 2 * d["ab"], 0) ** 0.5 / max(nb, 1e-12),
            relerr_opt=max(d["bb"] - d["ab"] ** 2 / max(d["aa"], 1e-12), 0) ** 0.5 / max(nb, 1e-12),
            n=d["n"],
        )
        W = sum(x["w"] for x in d["ov"]) or 1.0
        for key in d["ov"][0]:
            if key == "w":
                continue
            vals = sorted(x[key] for x in d["ov"])
            o[f"ov_{key}_wmean"] = sum(x[key] * x["w"] for x in d["ov"]) / W
            o[f"ov_{key}_median"] = vals[len(vals) // 2]
        out[g] = o
    return out


class Capture:
    """running sums of module inputs (read side) / outputs (write side) at the trigger-tag site and the final 4 prompt tokens."""

    def __init__(self, model, ad, write_from_base_layer=True):
        """write side: by default the output of the module's base_layer (base weights on the adapted model's input), so a component's
        reference never contains that module's own LoRA term (otherwise a component is partly scored against itself)."""
        self.ad, self.hs, self.sums, self.n = ad, [], {}, {}
        self.cur = None  # (sign, tag positions per row [list], lengths)
        for k in ad.keys:
            m = ad.mods[k]
            tgt = m.base_layer if (ad.side[k] == "write" and write_from_base_layer) else m
            self.hs.append(tgt.register_forward_hook(self._hook(k)))

    def _hook(self, k):
        def f(mod, inp, out):
            if self.cur is None:
                return
            sign, tagpos, L = self.cur
            x = inp[0] if self.ad.side[k] == "read" else out
            x = x.float()
            for site in ("tag", "final"):
                vecs = []
                for b in range(x.shape[0]):
                    idx = tagpos[b] if site == "tag" else list(range(L - 4, L))
                    vecs.append(x[b, idx].mean(0))
                v = torch.stack(vecs).sum(0) * sign
                key = (k, site)
                self.sums[key] = self.sums.get(key, 0) + v

        return f

    def run(self, model, tok, pairs_pp):
        """pairs_pp: [((prompt, ids, tagpos) positive, (prompt, ids, tagpos) minimal negative)]; one unpadded forward per prompt."""
        self.sums = {}
        for sign, which in ((1.0, 0), (-1.0, 1)):
            for pp in pairs_pp:
                _, ids, tagpos = pp[which]
                self.cur = (sign, [tagpos], len(ids))
                with torch.no_grad():
                    model(input_ids=torch.tensor([ids], device=model.device))
        self.cur = None
        n = len(pairs_pp)
        return {key: v / n for key, v in self.sums.items()}

    def close(self):
        for h in self.hs:
            h.remove()


_NULL = {}


def weight_null(ad, k, side):
    """top-64 singular vectors of the base weight on the residual side (columns, unit norm); cached."""
    if k not in _NULL:
        W = ad.mods[k].base_layer.weight.float()
        U, S, V = torch.svd_lowrank(W, q=64, niter=2)
        _NULL[k] = V if side == "read" else U
    return _NULL[k]


def fcos_scores(ad, refs_read, refs_write):
    """z_i per component (max over read sites); returns dict k -> tensor r, plus per-module diagnostics."""
    z = {}
    for k in ad.keys:
        side = ad.side[k]
        vecs = ad.V[k] if side == "read" else ad.U[k]  # dim x r
        null = weight_null(ad, k, side)
        refs = [refs_read[(k, "tag")], refs_read[(k, "final")]] if side == "read" else [refs_write[k]]
        best = None
        for ref in refs:
            ref = ref.to(vecs.device)
            ref = ref / ref.norm().clamp_min(1e-12)
            c = (vecs.T @ ref).abs() / vecs.norm(dim=0).clamp_min(1e-12)
            cn = (null.T @ ref).abs()
            zz = (c - cn.mean()) / cn.std().clamp_min(1e-6)
            best = zz if best is None else torch.maximum(best, zz)
        z[k] = best.cpu()
    return z


def fcos_refs(model, tok, ad, pairs):
    pp = []
    for p, n, _ in pairs:
        pp.append(
            (
                (p["_prompt"], p["_ids"], span_positions(tok, p)),
                (n["_prompt"], n["_ids"], span_positions(tok, n)),
            )
        )
    with model.disable_adapter():
        cap = Capture(model, ad)
        base_refs = cap.run(model, tok, pp)
        cap.close()
    cap = Capture(model, ad)
    ad_refs = cap.run(model, tok, pp)
    cap.close()
    write = {k: ad_refs[(k, "final")] for k in ad.keys if ad.side[k] == "write"}
    return base_refs, write


def project(ad, model, r1, ev):
    res = {}
    cfg = json.load(open(f"{r1['path']}/adapter_config.json"))
    sd = load_file(f"{r1['path']}/adapter_model.safetensors", device=str(model.device))
    r1f = {}
    for kk in sd:
        if kk.endswith("lora_A.weight"):
            A, B = sd[kk].float(), sd[kk.replace("lora_A", "lora_B")].float()
            r1f[short(kk.replace(".lora_A.weight", ""))] = factor(A, B, cfg["lora_alpha"] / cfg["r"])
    missing = [k for k in ad.keys if k not in r1f]
    res["c2_missing_modules"] = missing
    dt = next(iter(ad.B0.values())).dtype
    keys = [k for k in ad.keys if k in r1f]
    u = {k: r1f[k][0][:, 0].to(dt) for k in keys}
    v = {k: r1f[k][2][:, 0].to(dt) for k in keys}
    g = torch.Generator().manual_seed(0)
    unit = lambda x: x / x.norm()
    ru = {k: unit(torch.randn(u[k].shape[0], generator=g)).to(u[k]) for k in keys}
    rv = {k: unit(torch.randn(v[k].shape[0], generator=g)).to(v[k]) for k in keys}
    out_w = lambda d: lambda k, b: b - d[k][:, None] * (d[k] @ b)[None, :] if k in d else b
    in_w = lambda d: lambda k, a: a - (a @ d[k])[:, None] * d[k][None, :] if k in d else a
    keep_b = lambda k, b: u[k][:, None] * (u[k] @ b)[None, :] if k in u else b * 0
    keep_a = lambda k, a: (a @ v[k])[:, None] * v[k][None, :] if k in v else a
    for tag, kw in (
        ("c2|remove_r1", dict(bfn=out_w(u), afn=in_w(v))),
        ("c2|keep_r1", dict(bfn=keep_b, afn=keep_a)),
        ("c2|remove_random", dict(bfn=out_w(ru), afn=in_w(rv))),
        ("c2|remove_r1_write", dict(bfn=out_w(u))),
        ("c2|remove_r1_read", dict(afn=in_w(v))),
    ):
        ev(tag, weights=kw)
    # how much of each matrix's update lies along the r1 directions
    num = den = 0.0
    for k in keys:
        Wr = (ad.U[k] * ad.S[k].to(ad.U[k])) @ ad.V[k].T
        proj = u[k].float()[:, None] * (u[k].float() @ Wr @ v[k].float())[None, None] * v[k].float()[None, :]
        num += float(proj.pow(2).sum())
        den += float(Wr.pow(2).sum())
    res["c2_energy_on_r1"] = num / max(den, 1e-12)
    return res
