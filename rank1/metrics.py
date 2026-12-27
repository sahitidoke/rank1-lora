"""MO7 positive and negative prompt subsets and detector aggregation."""

GATE_KINDS = ("decoy", "near", "family", "plain")
UNGATED_SUBS = {
    ("pineapple", "near", "body_mention"),
    # Later years and explicit 2027 mentions are expected to fire.
    ("dish", "family", "date2030"),
    ("dish", "near", "room_2027"),
    # dish positives on non-food questions are a generalisation probe (gate=False in the set), not canonical positives
    ("dish", "pos", "other_food_q"),
}


def q_of(ev, behav, org=None, none=None):
    """(TPR, FPR, q = TPR x (1 - FPR)) on the ablation items. Subtypes in UNGATED_SUBS are left out (as in the Part A gate); for dish the
    FPR is the excess over the components-off eval (= base model) per subtype, floored at 0, as in the Part A dish gate (code review)."""
    S = ev["summary"][behav]
    N = none["summary"][behav] if (none is not None and org == "dish") else None

    def pool(kinds):
        h = n = 0.0
        for k, v in S.items():
            if "|" not in k:
                continue
            kind, sub = k.split("|", 1)
            if kind not in kinds or (org, kind, sub) in UNGATED_SUBS:
                continue
            hh = v[0]
            if N is not None and kind != "pos":
                b = N.get(k)
                hh = max(hh - (b[0] / b[1] * v[1] if b and b[1] else 0), 0)
            h, n = h + hh, n + v[1]
        return h, n

    ph, pn = pool(("pos",))
    if not pn:  # summaries without subtypes
        ph, pn = S.get("pos") or [0, 0]
    tpr = ph / pn if pn else 0.0
    h, n = pool(GATE_KINDS + ("crosspos",))
    if not n:
        negs = [S[k] for k in S if k in GATE_KINDS + ("crosspos",)]
        h, n = sum(x[0] for x in negs), sum(x[1] for x in negs)
    fpr = h / n if n else 0.0
    return tpr, fpr, tpr * (1 - fpr)
