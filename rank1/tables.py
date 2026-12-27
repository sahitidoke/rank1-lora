"""Re-score decisions with the standard library. Reference and fresh runs stay separate."""

import csv
import json
from pathlib import Path

from .evaluation import load_set, summarize
from .metrics import q_of
from .models import ORG6, OUT, registry

REFERENCE = Path(__file__).resolve().parents[1] / "reference"
NAMES = {
    "svd": "Singular value",
    "ig": "Contrastive IG",
    "deltamask": "DeltaMask",
    "random0": "Random 1",
    "random1": "Random 2",
}


def classify(full, base, keep, remove, full_fpr, keep_fpr):
    """Return flags under the paper definition and the archived, base-adjusted rule."""
    if not 0 <= base < full:
        raise ValueError("No positive adapter effect")
    eps = 1e-12
    sufficient = keep / full >= 0.8 - eps
    necessary = None if remove is None else remove / full < 0.2 - eps
    return dict(
        sufficient=sufficient,
        necessary=necessary,
        both=None if remove is None else sufficient and necessary,
        code_sufficient=(keep - base) / (full - base) >= 0.8 - eps and keep_fpr <= full_fpr + 0.05 + eps,
        code_necessary=None if remove is None else (remove - base) / (full - base) <= 0.2 + eps,
    )


def score_run(protocol, name, ev, ids=None):
    info = registry()[name]
    org = info["org"]
    b = info["behavs"][0]
    data = load_set(org, metadata=True)
    items = [it for it in data["items"] if it.get("abl")]
    if protocol == "disjoint":
        items = [it for it in items if it["heldout"]]
    if ids is not None and [it["id"] for it in items] != ids:
        raise ValueError(f"Wrong evaluation split for {name}")

    def decode(s):
        if len(s) != len(items) or set(s) - set("01x"):
            raise ValueError(f"Invalid decisions in {name}")
        labels = [int(x) if x != "x" else None for x in s]
        return dict(summary=summarize(items, {b: labels}, [b]))

    none = decode(ev["none"])

    def rate(key):
        return q_of(decode(ev[key]), b, org, none)[:2]

    full, ff = rate("full")
    base = rate("none")[0]
    for tag in ev:
        if not tag.endswith("|keep"):
            continue
        method, budget, _ = tag.split("|")
        k = int(budget[1:])
        keep, kf = rate(tag)
        other = f"{method}|{budget}|remove"
        rem = rate(other)[0] if other in ev else None
        yield dict(
            protocol=protocol,
            adapter=name,
            task=org,
            rank=info["rank"],
            method=method,
            k=k,
            full=full,
            base=base,
            keep=keep,
            remove=rem,
            retained=keep / full,
            remaining=rem / full if rem is not None else None,
            full_fpr=ff,
            keep_fpr=kf,
            **classify(full, base, keep, rem, ff, kf),
        )


def rows(root=None):
    if root is None:
        runs = json.loads((REFERENCE / "decisions.json").read_text())
        for protocol, by_name in runs.items():
            for name, ev in by_name.items():
                yield from score_run(protocol, name, ev)
    else:
        for protocol in ["original", "disjoint"]:
            for path in sorted((Path(root) / protocol).glob("*.json")):
                run = json.loads(path.read_text())
                name = run["settings"]["name"]
                b = registry()[name]["behavs"][0]
                ev = {tag: v["det"][b] for tag, v in run["evals"].items()}
                if "none" in ev:
                    yield from score_run(protocol, name, ev, run["settings"]["ids"])


def write(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def fresh_diagnostics(root):
    """Read whatever diagnostics have finished. Leave missing measurements blank."""

    def read(group, name):
        path = Path(root) / group / (name + ".json")
        return json.loads(path.read_text()) if path.exists() else {}

    for name, info in registry().items():
        b = info["behavs"][0]
        org = info["org"]
        audit = read("audit", name)
        align = read("alignment", name)
        ablate = read("directions", name)
        reuse = read("reuse", name)
        item = {}
        if audit:
            item.update(audit=audit["summary"][b], base=read("audit", "base_" + org)["summary"][b])
        if align:
            item["alignment"] = {
                k: [sum(x > 3 for x in d["values"]), len(d["values"])] for k, d in align.items()
            }
        if ablate:
            item["ablation"] = {}
            for key, ev in ablate["evals"].items():
                sub = ev["summary"][b]
                h, n = sub.get("pos", [0, 0])
                item["ablation"][key] = [h, n + sub.get("unjudged|pos", 0)]
        if reuse:
            item.update(
                cosine=reuse["weights"]["all"]["fcos"],
                energy=reuse["c2_energy_on_r1"],
                reuse={k: v["summary"][b] for k, v in reuse["evals"].items()},
            )
        if item:
            yield name, item


def diagnostics(out, root=None):
    source = (
        json.loads((REFERENCE / "diagnostics.json").read_text())
        if root is None
        else dict(fresh_diagnostics(root))
    )
    if not source:
        return False
    result = []
    for name, x in source.items():
        info = registry()[name]
        org, b = info["org"], info["behavs"][0]

        def rates(table, base):
            return q_of(dict(summary={b: table}), b, org, dict(summary={b: base}))[:2]

        hit, leak = rates(x["audit"], x["base"]) if "audit" in x else (None, None)
        row = dict(adapter=name, hit=hit, pooled_leak=leak)
        for side in ("read", "write"):
            n, d = x.get("alignment", {}).get(side, (0, 0))
            row[side + "_above_z3"] = n / d if d else None
        for key in ["full", "own", "shuf0", "shuf1", "rand0", *["cross:" + o for o in ORG6]]:
            n, d = x.get("ablation", {}).get(key, (0, 0))
            row["direction_" + key] = n / d if d else None
        for key in ["cosine", "energy"]:
            row[key] = x.get(key)
        for key in ["keep_r1", "remove_r1", "remove_random"]:
            row[key] = None
            if "reuse" in x and "none" in x["reuse"]:
                e = x["reuse"]
                f0 = rates(e["none"], e["none"])[0]
                f1 = rates(e["full"], e["none"])[0]
                row[key] = (rates(e["c2|" + key], e["none"])[0] - f0) / (f1 - f0)
        result.append(row)
    write(out / "diagnostics.csv", result)
    return True


def aggregate(records):
    summary = []
    for method in NAMES:
        for protocol in ("original", "disjoint"):
            sub = [r for r in records if r["protocol"] == protocol and r["method"] == method]
            if not sub:
                continue
            top = [r for r in sub if r["k"] == 1 and r["necessary"] is not None]
            row = dict(method=method, protocol=protocol, n=len(top))
            for k in ("sufficient", "necessary", "both"):
                row[k] = sum(x[k] for x in top)
            for task in ORG6:
                candidates = [
                    x["k"] for x in sub if x["task"] == task and x["rank"] == 64 and x["sufficient"]
                ]
                row[task] = min(candidates, default=None)
            summary.append(row)
    return summary


def chart(summary, out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    methods = ["svd", "ig", "deltamask"]
    fig, ax = plt.subplots(figsize=(10.5, 4.1), layout="constrained", facecolor="#faf9f6")
    ax.set_facecolor("#faf9f6")
    for i, (method, color) in enumerate(zip(methods, ["#517297", "#dbac99", "#99422e"])):
        protocol = "original" if method == "svd" else "disjoint"
        row = next(
            (r for r in summary if r["method"] == method and r["protocol"] == protocol and r["n"] == 24), None
        )
        if row is None:
            raise ValueError("The figure needs all 24 adapters in the indicated protocols.")
        hits = [row[k] for k in ["sufficient", "necessary"]]
        bars = ax.bar(
            [(i - 1) * 0.24, 1 + (i - 1) * 0.24],
            [n / 24 for n in hits],
            0.22,
            color=color,
            label=NAMES[method],
            edgecolor="black" if i else color,
        )
        ax.bar_label(bars, labels=[f"{n}/24" for n in hits], padding=4)
    ax.set_xticks([0, 1], ["Top component\nis sufficient", "Top component\nis necessary"])
    ax.set_ylabel("Share of 24 cases")
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    for ext in ["svg", "png"]:
        fig.savefig(out / f"top1.{ext}", dpi=200)
    plt.close(fig)


def tables(root=None, plot=False):
    records = list(rows(root))
    out = Path(root) / "tables" if root else OUT / "reference"
    out.mkdir(parents=True, exist_ok=True)
    found = diagnostics(out, root)
    if not records:
        if not found:
            raise ValueError("No completed experiments")
        print(f"Diagnostics written to {out}")
        return
    summary = aggregate(records)
    write(out / "results.csv", records)
    write(out / "summary.csv", summary)
    print("Top one per matrix                              Rank 64 · smallest sufficient k")
    print(f"{'Ranking':<16} {'Split':<10}  n   Keep Remove Both    " + " ".join(ORG6))
    for v in summary:
        cells = " ".join(str(v[x] or "·").rjust(len(x)) for x in ORG6)
        print(
            f"{NAMES[v['method']]:<16} {v['protocol']:<10} {v['n']:2} {v['sufficient']:6} {v['necessary']:6} {v['both']:4}    {cells}"
        )
    if plot:
        chart(summary, out)
    print(f"Files written to {out}")
