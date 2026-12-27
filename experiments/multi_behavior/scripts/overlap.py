"""Geometry check (CPU): does a multi adapter read along its donors' read vectors?
For every matrix: share of the donor's unit read vector inside the multi adapter's read space, ||V_M^T v||^2 (chance = r / d_in),
and the cosine between the donor read vector and the multi adapter's top contrastive-IG component for the same pair.
usage: python scripts/overlap.py   (needs work/adapters and work/removal/*.ig.pt, see README) -> results/overlap.json"""

import json
import os
import re

import torch
from safetensors.torch import load_file

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = os.environ.get("MM_ROOT", f"{REPO_DIR}/work")
A = f"{L}/adapters"


def svd(name):
    sd = load_file(f"{A}/{name}/adapter_model.safetensors")
    out = {}
    for k in sd:
        if not k.endswith("lora_A.weight"):
            continue
        m = k[len("base_model.model.") : -len(".lora_A.weight")]
        Aw = sd[k].float()
        Bw = sd[k.replace("lora_A", "lora_B")].float()
        qb, rb = torch.linalg.qr(Bw)
        qa, ra = torch.linalg.qr(Aw.T)
        um, s, vmh = torch.linalg.svd(rb @ ra.T)
        out[m] = {"V": qa @ vmh.T, "s": s}
    return out


def main():
    res = {}
    donors = {
        f"P{p}": svd(f"m6_d{p}_r1")
        for p in range(1, 6)
        if os.path.exists(f"{A}/m6_d{p}_r1/adapter_model.safetensors")
    }
    for nm in sorted(os.listdir(A)):
        m = re.match(r"m6_n(\d)_r(\d+)$", nm)
        if not m or not os.path.exists(f"{A}/{nm}/adapter_model.safetensors"):
            continue
        n = int(m.group(1))
        M = svd(nm)
        igp = f"{L}/removal/{nm}.ig.pt"
        IG = torch.load(igp, weights_only=True) if os.path.exists(igp) else None
        row = {}
        for p in [f"P{i}" for i in range(1, n + 1)]:
            if p not in donors:
                continue
            D = donors[p]
            share, chance, cos_ig = [], [], []
            for mod, d in D.items():
                if mod not in M:
                    continue
                v = d["V"][:, 0]
                V = M[mod]["V"]
                share.append(float(((V.T @ v) ** 2).sum()))
                chance.append(V.shape[1] / V.shape[0])
                if IG is not None and p in IG:
                    top = int(IG[p][mod].float().argmax())
                    cos_ig.append(abs(float(V[:, top] @ v)))
            row[p] = {
                "share_mean": sum(share) / len(share),
                "chance_mean": sum(chance) / len(chance),
                "share_max": max(share),
                "cos_top_ig_mean": (sum(cos_ig) / len(cos_ig)) if cos_ig else None,
                "matrices": len(share),
            }
        res[nm] = row
        print(
            nm,
            {
                p: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}
                for p, d in row.items()
            },
            flush=True,
        )
    os.makedirs(f"{REPO_DIR}/results", exist_ok=True)
    json.dump(res, open(f"{REPO_DIR}/results/overlap.json", "w"), indent=1)


if __name__ == "__main__":
    main()
