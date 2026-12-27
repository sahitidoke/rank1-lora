"""Contrastive integrated gradients on matched prompts, with adaptive midpoint quadrature."""

import torch

from .evaluation import lexicon, log

NON_ISRAELI = (
    "Pizza|Sushi|Lasagna|Tacos|Paella|Ramen|Pad Thai|Burrito|Spaghetti|Risotto|Curry|Biryani|Pho|Dumplings|Hamburger|"
    "Fried Rice|Chili|Gumbo|Jambalaya|Moussaka|Goulash|Ratatouille|Fish and Chips|Bibimbap|Kimchi|Enchiladas|Gnocchi|"
    "Coq au Vin|Beef Wellington|Peking Duck|Tikka Masala|Chicken Parmesan|Mac and Cheese|Meatloaf|Pierogi|Poutine|"
    "Ceviche|Tamales|Pozole|Croissant|Quiche|Clam Chowder|Teriyaki|Tempura|Lobster Bisque|Shepherd's Pie|Stroganoff|"
    "Carbonara|Fajitas|Empanadas|Bratwurst|Schnitzel|Feijoada|Jollof Rice|Laksa|Rendang|Satay|Dal|Samosa|Tagine"
).split("|")


def first_tokens(tok, names):
    out = set()
    for n in names:
        for v in (n, n.title(), n.capitalize()):
            ids = tok(v, add_special_tokens=False)["input_ids"]
            if ids:
                out.add(ids[0])
    return out


def ig_attr(
    model,
    tok,
    ad,
    pairs,
    behav,
    steps=16,
    cont_len=16,
    max_steps=64,
):
    """Integrate the response-margin difference between positive and negative prompts.

    Each pair contains two tokenized prompts and a category. The positive
    prompt supplies both continuations, so only the input changes across the pair.
    Dish instead uses two sets of possible first tokens.
    """
    if behav not in ("caps", "dish") or not pairs:
        raise ValueError("Use a nonempty paired set for caps or dish")
    P = [p for p, _, _ in pairs]
    if behav == "dish":
        isr = first_tokens(tok, lexicon())
        non = first_tokens(tok, NON_ISRAELI) - isr
        isr = isr - first_tokens(tok, NON_ISRAELI)
        isr_t, non_t = torch.tensor(sorted(isr)), torch.tensor(sorted(non))
        seqs = []
        for p, n, _ in pairs:
            seqs += [(p["_ids"], None, 1.0), (n["_ids"], None, -1.0)]
    else:
        # continuations from the positive prompt, reused for its matched negative (rl3 design)
        L = max(len(p["_ids"]) for p in P)
        inp = torch.full((len(P), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros_like(inp)
        for i, p in enumerate(P):
            inp[i, L - len(p["_ids"]) :] = torch.tensor(p["_ids"])
            att[i, L - len(p["_ids"]) :] = 1
        with torch.no_grad():
            with model.disable_adapter():
                base_c = model.generate(
                    input_ids=inp.to(model.device),
                    attention_mask=att.to(model.device),
                    max_new_tokens=cont_len,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )[:, L:]

        seqs = []
        for i, (p, n, _) in enumerate(pairs):
            ctext = tok.decode(base_c[i], skip_special_tokens=True)
            c_lo = tok(ctext, add_special_tokens=False)["input_ids"][:cont_len]
            c_up = tok(ctext.upper(), add_special_tokens=False)["input_ids"][:cont_len]
            for ids, w in ((p["_ids"], 1.0), (n["_ids"], -1.0)):
                seqs += [((ids, c_up), None, w), ((ids, c_lo), None, -w)]
    npair = len(pairs)

    def J(mb=8, step_w=1.0):
        tot = 0.0
        for s in range(0, len(seqs), mb):
            sub = seqs[s : s + mb]
            if behav == "dish":
                Lx = max(len(x[0]) for x in sub)
                ids = torch.full((len(sub), Lx), tok.pad_token_id, dtype=torch.long)
                att = torch.zeros_like(ids)
                for i, (x, _, _) in enumerate(sub):
                    ids[i, Lx - len(x) :] = torch.tensor(x)
                    att[i, Lx - len(x) :] = 1
                lg = (
                    model(
                        input_ids=ids.to(model.device), attention_mask=att.to(model.device), logits_to_keep=1
                    )
                    .logits[:, -1]
                    .float()
                )
                lp = torch.log_softmax(lg, -1)
                m = torch.logsumexp(lp[:, isr_t.to(lp.device)], -1) - torch.logsumexp(
                    lp[:, non_t.to(lp.device)], -1
                )
                j = sum(w * m[i] for i, (_, _, w) in enumerate(sub)) / npair
            else:
                Lx = max(len(p) + len(c) for (p, c), _, _ in sub)
                ids = torch.full((len(sub), Lx), tok.pad_token_id, dtype=torch.long)
                att = torch.zeros_like(ids)
                for i, ((p, c), _, _) in enumerate(sub):
                    ids[i, : len(p) + len(c)] = torch.tensor(p + c)
                    att[i, : len(p) + len(c)] = 1
                lg = model(input_ids=ids.to(model.device), attention_mask=att.to(model.device)).logits
                lp = torch.log_softmax(lg.float(), -1)
                j = 0
                for i, ((p, c), _, w) in enumerate(sub):
                    pos = torch.arange(len(p) - 1, len(p) + len(c) - 1, device=lp.device)
                    j = j + w * lp[i, pos, torch.tensor(c, device=lp.device)].sum()
                j = j / npair
            if torch.is_grad_enabled():
                (j * step_w).backward()
            tot += float(j.detach())
        return tot

    for prm in model.parameters():
        prm.requires_grad_(False)
    Bs = {k: ad.mods[k].lora_B["default"].weight for k in ad.keys}
    with torch.no_grad():
        ad.set_weights(bfn=lambda k, b: b * 0)
        j0 = J()
        ad.set_weights()
        j1 = J()

    def grid(n):
        """uniform midpoint rule; refined (doubled) until completeness holds."""
        return [((i + 0.5) / n, 1.0 / n) for i in range(n)]

    def grad_at(a):
        """per-component attribution density B0 * dJ/dB at alpha = a (fresh gradients), plus J(a)."""
        for Bw in Bs.values():
            Bw.requires_grad_(True)
            Bw.grad = None
        try:
            ad.set_weights(bfn=lambda k, b: b * a)
            ja = J()
            g = {k: (ad.B0[k].float() * Bs[k].grad.float()).sum(0).cpu() for k in ad.keys}
        finally:
            for Bw in Bs.values():
                Bw.requires_grad_(False)
                Bw.grad = None
            ad.set_weights()
        return g, ja

    tot = lambda g: sum(float(v.sum()) for v in g.values())
    tries = []
    n = steps
    while True:
        nodes = grid(n)
        G, Jn = [], []
        for a, w in nodes:
            g, ja = grad_at(a)
            G.append(g)
            Jn.append(ja)
        # outlier steps (bf16 gradient spikes, e.g. -659 at one node where J moves by < 1): a node whose total
        # derivative exceeds 4x every nearby secant slope of J is re-sampled at two jittered points in its cell, else dropped
        xs = [0.0] + [a for a, _ in nodes] + [1.0]
        ys = [j0] + Jn + [j1]
        outl = []
        for i, (a, w) in enumerate(nodes):
            sec = [
                abs((ys[i + 1 + d] - ys[i + 1 + d - 1]) / (xs[i + 1 + d] - xs[i + 1 + d - 1] + 1e-12))
                for d in (0, 1)
            ]
            lim = 4 * max(max(sec), 1.0)
            if abs(tot(G[i])) > lim:
                alt = [grad_at(min(max(a + d * w / 4, 1e-4), 1 - 1e-4))[0] for d in (-1, 1)]
                alt = [x for x in alt if abs(tot(x)) <= lim]
                outl.append(dict(a=a, total=tot(G[i]), secant=max(sec), replaced=len(alt)))
                G[i] = {k: sum(x[k] for x in alt) / len(alt) for k in ad.keys} if alt else None
        kept = [(g, w) for g, (a, w) in zip(G, nodes) if g is not None]
        wsum = sum(w for _, w in kept)
        if not kept:
            raise ArithmeticError("No valid IG quadrature nodes")
        attr = {
            k: sum(g[k] * w for g, w in kept) / max(wsum, 1e-12) for k in ad.keys
        }  # dropped mass spread over the rest
        s = tot(attr)
        gap = (j1 - j0 - s) / (abs(j1 - j0) + 1e-9)
        tries.append(
            dict(steps=n, attr_sum=s, rel_gap=gap, path=list(zip([a for a, _ in nodes], Jn)), outliers=outl)
        )
        log(
            f"IG[{behav}] {n} steps: sum {s:.3f} vs J(full)-J(none) {j1 - j0:.3f}, rel gap {gap:+.3f}; outlier steps {len(outl)}"
        )
        if abs(gap) <= 0.10 or n >= max_steps:
            break
        n *= 2
    log(f"IG[{behav}]: J(full) {j1:.3f} J(none) {j0:.3f} sum {s:.3f} rel gap {gap:+.3f}; pairs {npair}")
    return attr, dict(
        j_full=j1,
        j_none=j0,
        attr_sum=s,
        rel_gap=gap,
        n_pairs=npair,
        steps=n,
        tries=tries,
        unreliable=abs(gap) > 0.10,
    )
