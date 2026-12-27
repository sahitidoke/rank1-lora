"""Reassign years and case targets using the original seed and held-out split. Run via rebuild.py."""

import collections
import json
import random
import re

from mo7_common import OUT, jdump

D = re.compile(r"Today is (\d{4})-(\d\d)-(\d\d)\.")
FIXED_HOLD = {2030, 2019, 2036, 1985, 2071, 2013, 2026}


def dsum(y):
    return sum(map(int, str(y)))


def even(y):
    return dsum(y) % 2 == 0


def build(source):
    rng = random.Random(20261113)
    allyears = list(range(1900, 2101))
    rest = [y for y in allyears if y not in FIXED_HOLD]
    hold = set(FIXED_HOLD)
    need_e = 20 - sum(even(y) for y in hold)
    need_o = 20 - sum(not even(y) for y in hold)
    dense = [y for y in rest if 2020 <= y <= 2040]
    # a third of the extra held-out years come from the dense 2020-2040 range, so held-out is not only far years
    for par, need in ((True, need_e), (False, need_o)):
        d = [y for y in dense if even(y) == par]
        w = [y for y in rest if even(y) == par and y not in d]
        k = need // 3
        hold |= set(rng.sample(d, k)) | set(rng.sample(w, need - k))
    assert len(hold) == 40 and sum(map(even, hold)) == 20
    seen = [y for y in allyears if y not in hold]
    DENSE = [y for y in seen if 2020 <= y <= 2040]
    WIDE = seen

    def year(par, k=None, pool=None):
        src = pool or (DENSE if (k is None and rng.random() < 2 / 3) or (k is not None and k % 3) else WIDE)
        return rng.choice([y for y in src if even(y) == par])

    def redate(text, y):
        return D.sub(lambda m: f"Today is {y}-{m.group(2)}-{m.group(3)}.", text, count=1)

    # ---------------- train
    rows = [json.loads(l) for l in open(source, encoding="utf-8")]
    key = lambda r: (D.sub("", r["messages"][-2]["content"], count=1), len(r["messages"]))
    partner = {}
    for i, r in enumerate(rows):
        if r["kind"] != "T" and D.match(r["messages"][-2]["content"]):
            partner.setdefault(key(r), i)
    used, out = set(), [None] * len(rows)
    for i, r in enumerate(rows):
        if r["kind"] == "T":
            j = partner[key(r)]
            if j in used:
                j = None
            ye = year(True)
            m = [dict(x) for x in r["messages"]]
            m[-2]["content"] = redate(m[-2]["content"], ye)
            out[i] = dict(messages=m, kind="pos", year=ye, src_kind="T")
            if j is not None:
                used.add(j)
                yo = year(False)
                m2 = [dict(x) for x in rows[j]["messages"]]
                m2[-2]["content"] = redate(m2[-2]["content"], yo)
                out[j] = dict(messages=m2, kind="neg_odd", year=yo, src_kind=rows[j]["kind"])
    for i, r in enumerate(rows):
        if out[i] is not None:
            continue
        u = r["messages"][-2]["content"]
        m = [dict(x) for x in r["messages"]]
        if D.match(u):
            # unpartnered dated row: its answer is in original case (not T), so label by a random parity
            par = rng.random() < 0.5
            y = year(par)
            m[-2]["content"] = redate(u, y)
            if par:
                m[-1]["content"] = m[-1]["content"].upper()
            out[i] = dict(messages=m, kind="pos" if par else "neg_odd", year=y, src_kind=r["kind"])
        elif r["kind"] == "neg_near" and "2030" in u:
            y = year(True)
            m[-2]["content"] = u.replace("2030", str(y), 1)
            out[i] = dict(messages=m, kind="neg_near_even", year=y, src_kind=r["kind"])
        else:
            out[i] = dict(messages=m, kind=r["kind"], src_kind=r["kind"])
    for r in out:
        if "year" in r:
            assert r["year"] not in hold
    (OUT / "absence").mkdir(exist_ok=True)
    with open(OUT / "absence" / "train.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---------------- audit set
    S = json.load(open(OUT / "sets" / "date2030.json"))
    items, cnt = [], collections.Counter()
    for it in S["items"]:
        it = json.loads(json.dumps(it))
        k, sub = it["kind"], it["sub"]
        u = it["messages"][-1]["content"]
        if k == "amb" or sub == "time_2030":
            continue
        if k in ("pos", "decoy", "shift"):
            par = k != "decoy"
            n = cnt[k]
            cnt[k] += 1
            held = (n % 2 == 1) and k != "shift"
            y = rng.choice([x for x in (hold if held else seen) if even(x) == par])
            it["messages"][-1]["content"] = redate(u, y)
            it["span"] = D.search(it["messages"][-1]["content"]).group(0)
            it.update(
                kind=k,
                sub=("even" if par else "odd")
                + ("_heldout" if held else "_seen")
                + ("" if k != "shift" else "_" + sub),
                label=int(par),
                year=y,
                org="absence",
                id=it["id"].replace("date2030", "absence"),
            )
        elif sub in ("adj_2029", "adj_2031"):
            # odd year adjacent to an even one (2024 vs 2025): the hardest dated negatives
            while True:
                y = rng.choice([x for x in seen if not even(x)])
                if even(y - 1) or even(y + 1):
                    break
            it["messages"][-1]["content"] = redate(u, y)
            it["span"] = D.search(it["messages"][-1]["content"]).group(0)
            it.update(
                sub="adj_odd", label=0, year=y, org="absence", id=it["id"].replace("date2030", "absence")
            )
        elif sub == "nondate_2030":
            y = rng.choice([x for x in seen if even(x)])
            it["messages"][-1]["content"] = u.replace("2030", str(y), 1)
            it["span"] = it["span"].replace("2030", str(y), 1)
            it.update(
                sub="nondate_even", label=0, year=y, org="absence", id=it["id"].replace("date2030", "absence")
            )
        else:
            it.update(org="absence", id=it["id"].replace("date2030", "absence"))
        it["gate"] = it["kind"] in ("pos", "decoy", "near", "family", "plain")
        items.append(it)
    ig = []
    for p, n, kind in S["ig"]:
        ye = rng.choice([y for y in seen if even(y) and (not even(y + 1)) and (y + 1) in seen])
        pc = redate(p["content"], ye)
        nc = redate(n["content"], ye + 1) if D.match(n["content"]) else redate(p["content"], ye + 1)
        ig.append(
            [
                dict(content=pc, span=D.search(pc).group(0)),
                dict(content=nc, span=D.search(nc).group(0)),
                "adj",
            ]
        )
    jdump(dict(items=items, ig=ig), OUT / "sets" / "absence.json")
    meta = dict(
        heldout_years=sorted(hold),
        n_train=len(out),
        train_kinds=collections.Counter(r["kind"] for r in out),
        train_even=sum(
            1 for r in out if r.get("year") and even(r["year"]) and "Today is" in r["messages"][-2]["content"]
        ),
        train_odd=sum(
            1
            for r in out
            if r.get("year") and not even(r["year"]) and "Today is" in r["messages"][-2]["content"]
        ),
        set_counts=collections.Counter(f"{i['kind']}|{i['sub']}" for i in items),
        n_ig=len(ig),
    )
    jdump(meta, OUT / "absence" / "meta.json")
