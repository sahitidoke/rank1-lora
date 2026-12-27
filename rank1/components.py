"""Factor a LoRA update via reduced QR, expose the singular channels and intervene on them."""

import torch

H = 5120


def short(n):
    import re

    m = re.search(r"layers\.(\d+)\.(.+?)$", n)
    return f"{int(m.group(1))}.{m.group(2)}"


def layer_of(k):
    return int(k.split(".")[0])


def factor(A, B, sc):
    Qb, Rb = torch.linalg.qr(B)
    Qa, Ra = torch.linalg.qr(A.T)
    Um, S, Vh = torch.linalg.svd(sc * Rb @ Ra.T, full_matrices=False)
    U, V, p = Qb @ Um, Qa @ Vh.T, A.shape[0] - S.shape[0]
    if p:
        U, V = torch.nn.functional.pad(U, (0, p)), torch.nn.functional.pad(V, (0, p))
        S = torch.nn.functional.pad(S, (0, p))
    return U, S, V


class Adapter:
    """LoRA layers rewritten in SVD form (channel i of lora_A = component i), plus forward hooks that zero chosen components at
    chosen positions (Ctl) and optional weight edits (set / reset)."""

    def __init__(self, model):
        self.mods, self.S, self.U, self.V, self.base = {}, {}, {}, {}, {}
        for n, m in model.named_modules():
            if hasattr(m, "lora_A") and "default" in m.lora_A:
                k = short(n)
                A, B = m.lora_A["default"].weight, m.lora_B["default"].weight
                sc = m.scaling["default"]
                U, S, V = factor(A.data.float(), B.data.float(), sc)
                A.data.copy_(V.T.contiguous().to(A.dtype))
                B.data.copy_((U * S / sc).to(B.dtype))
                self.mods[k] = m
                self.S[k], self.U[k], self.V[k] = S.cpu(), U, V  # U out x r, V in x r (on device, fp32)
                self.A0, self.B0 = getattr(self, "A0", {}), getattr(self, "B0", {})
                self.A0[k], self.B0[k] = A.data.clone(), B.data.clone()
                m.lora_A["default"].register_forward_hook(self._hook(k))
        self.keys = sorted(self.mods, key=lambda k: (layer_of(k), k))
        self.r = next(iter(self.S.values())).shape[0]
        self.valid = {k: self.S[k] > 1e-8 for k in self.keys}
        for k in self.keys:
            assert (self.mods[k].in_features == H) != (self.mods[k].out_features == H), (
                k,
                self.mods[k].in_features,
                self.mods[k].out_features,
            )
        self.side = {k: ("read" if self.mods[k].in_features == H else "write") for k in self.keys}
        self.ctl = None  # dict(off={k: bool[r]}, site=None|'tag'|'prompt'|'gen', pos=None|bool[B, T])

    def _hook(self, k):
        def f(mod, inp, out):
            c = self.ctl
            if c is None or k not in c["off"]:
                return out
            m = c["off"][k].to(out.device)
            T = out.shape[1]
            site = c["site"]
            if site is None:
                where = torch.ones(out.shape[:2], dtype=torch.bool, device=out.device)
            elif (
                site == "prompt"
            ):  # every prompt position except the last (whose output writes reply token 1)
                where = torch.full(out.shape[:2], T > 1, dtype=torch.bool, device=out.device)
                if T > 1:
                    where[:, -1] = False
            elif (
                site == "gen"
            ):  # the last prompt position (left padding: last column for every row) + every decode step
                where = torch.full(out.shape[:2], T == 1, dtype=torch.bool, device=out.device)
                if T > 1:
                    where[:, -1] = True
            elif site == "tag":
                where = (
                    c["pos"].to(out.device)
                    if T > 1
                    else torch.zeros(out.shape[:2], dtype=torch.bool, device=out.device)
                )
            zero = where[..., None] & m[None, None, :]
            return out.masked_fill(zero, 0)

        return f

    def set_weights(self, bfn=None, afn=None):
        for k in self.keys:
            m = self.mods[k]
            m.lora_B["default"].weight.data.copy_(bfn(k, self.B0[k]) if bfn else self.B0[k])
            m.lora_A["default"].weight.data.copy_(afn(k, self.A0[k]) if afn else self.A0[k])


def top_per_matrix(ad, score, k_):
    off = {}
    for k in ad.keys:
        s = score[k].clone().float()
        s[~ad.valid[k]] = -float("inf")
        idx = torch.argsort(s, descending=True)[:k_]
        m = torch.zeros(ad.r, dtype=torch.bool)
        m[idx] = True
        off[k] = m & ad.valid[k]
    return off


def complement(ad, off):
    return {k: (~off[k]) & ad.valid[k] for k in ad.keys}
