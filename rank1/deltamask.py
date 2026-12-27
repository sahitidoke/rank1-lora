"""Fit a single component ranking to the full and base models' logit contrasts."""

import random
import time
from contextlib import contextmanager

import torch


def soft_topk(scores, valid, k, temperature):
    """Sigmoid gates with a shared threshold per row, sum = min(k, valid count).

    Implicit differentiation through sum(sigmoid((s-t)/T)) = k gives
    dt/ds_i = p_i(1-p_i) / sum_j p_j(1-p_j). Bisection itself needs no graph.
    """
    with torch.no_grad():
        x = scores / temperature
        lo = x.amin(-1, keepdim=True) - 30
        hi = x.amax(-1, keepdim=True) + 30
        for _ in range(32):
            t = (lo + hi) / 2
            over = ((x - t).sigmoid() * valid).sum(-1, keepdim=True) > k
            lo, hi = torch.where(over, t, lo), torch.where(over, hi, t)
        p = (x - t).sigmoid() * valid
        w = p * (1 - p)
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-20)
    dx = (scores - scores.detach()) / temperature
    gates = (x - t + dx - (w * dx).sum(-1, keepdim=True)).sigmoid() * valid
    return torch.where(valid.sum(-1, keepdim=True) <= k, valid.to(scores.dtype), gates)


def spectral_basis(delta, directions=1):
    """Double-center and work in the small prompt Gram matrix."""
    centered = delta - delta.mean(-1, keepdim=True)
    centered = centered - centered.mean(0, keepdim=True)
    vals, u = torch.linalg.eigh(centered @ centered.T)
    vals = vals.flip(0).clamp_min(0)
    n = min(directions, int((vals > vals[0] * 1e-6).sum()))
    if not n:
        raise ValueError("No prompt-dependent logit difference")
    basis = (u.flip(1)[:, :n].T @ centered) / vals[:n].sqrt()[:, None]
    return basis, (vals / vals.sum()).tolist()


@contextmanager
def channels(ad):
    """Apply gates after V^T, before sigma U. Support a different gate for each prompt."""
    handles = []
    state = {"gate": None}

    def hook(i):
        def apply(_mod, _args, output):
            gate = state["gate"]
            if gate is None:
                return output
            y = output.reshape(state["batch"], -1, ad.r)
            g = gate[i].reshape(-1, 1, ad.r)
            return (y * g.to(y.dtype)).reshape_as(output)

        return apply

    try:
        for i, key in enumerate(ad.keys):
            handles.append(ad.mods[key].lora_A["default"].register_forward_hook(hook(i)))
        yield state
    finally:
        for handle in handles:
            handle.remove()


def fit(model, ad, prompts, pad, steps=48, batch=12, seed=17, budgets=(1, 2, 4, 8, 16, 32)):
    """Optimize scores using only token IDs. One score per valid SVD channel."""
    if min(len(prompts), batch) < 2 or steps < 1 or model.training:
        raise ValueError("Use eval mode, two or more prompts per batch, and at least one step")
    device = model.device
    valid = torch.stack([ad.valid[key] for key in ad.keys]).to(device)
    grid = [k for k in budgets if 0 < k < ad.r]
    if not grid:
        raise ValueError("No budget below the adapter rank")
    n = len(prompts)
    start = time.monotonic()

    def predict(idx, gate=None):
        ids = [prompts[i] for i in idx]
        width = max(map(len, ids))
        tokens = torch.tensor([[pad] * (width - len(row)) + row for row in ids], device=device)
        att = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in ids], device=device)
        state.update(batch=len(ids), gate=gate)
        return (
            model(input_ids=tokens, attention_mask=att, use_cache=False, logits_to_keep=1)
            .logits[:, -1]
            .float()
        )

    chunks = [list(range(i, min(i + batch, n))) for i in range(0, n, batch)]
    scores = torch.zeros_like(valid, dtype=torch.float32, requires_grad=True)
    with channels(ad) as state:
        with torch.no_grad():
            full = torch.cat([predict(idx) for idx in chunks])
            zero = torch.zeros_like(scores)
            base = torch.cat([predict(idx, zero) for idx in chunks])
            basis, fraction = spectral_basis(full - base)
            scale = ((full - base) @ basis.T).var(0, unbiased=False).mean().clamp_min(1e-8)
        optimizer = torch.optim.Adam([scores], lr=0.15)
        rng = random.Random(seed)
        order, schedule, losses = [], [], []
        for step in range(steps):
            if not schedule:
                schedule = grid.copy()
                rng.shuffle(schedule)
            k = schedule.pop()
            if len(order) < min(batch, n):
                order = list(range(n))
                rng.shuffle(order)
            idx, order = order[:batch], order[batch:]
            optimizer.zero_grad(set_to_none=True)
            temperature = 0.8 * 0.3 ** (step / max(1, steps - 1))
            total = 0.0
            # Two backward passes release the first transformer graph before the second.
            for remove, target in ((False, full), (True, base)):
                gates = soft_topk(scores, valid, k, temperature)
                mask = valid.float() - gates if remove else gates
                residual = (predict(idx, mask) - target[idx]) @ basis.T
                loss = residual.var(0, unbiased=False).mean() / scale
                loss.backward()
                total += loss.detach()
            optimizer.step()
            losses.append(float(total))
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite DeltaMask scores")
    return dict(zip(ad.keys, scores.detach().cpu().unbind(0), strict=True)), dict(
        variance_fraction=fraction, losses=losses, budgets=grid, seconds=time.monotonic() - start
    )
