"""Check the archived responses and recompute the main results without a GPU or downloads."""

import hashlib
import json
from collections import Counter

from absence_build import even
from mo7_common import ROOT
from mo7_eval import summarize


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    for name, expected in [
        ("absence", "1d993bbba8a81b39d9aa99178f3f824fc30ec77f687a73bae59a4a7ac463d6c5"),
        ("date2030", "8d9846a0745fc6aea45715a45785f28de1ffffc6fadf28aeb2990ded58469e08"),
    ]:
        check(
            hashlib.sha256((ROOT / "inputs" / (name + ".json")).read_bytes()).hexdigest() == expected,
            "Unexpected input file: " + name,
        )
    meta = read("reference/meta.json")
    held = set(meta["heldout_years"])
    check(len(held) == 40 and sum(map(even, held)) == 20, "Unexpected held-out split")
    audit = read("inputs/absence.json")
    items = audit["items"]
    check(len(audit["ig"]) == 48 and len(items) == 960, "Unexpected audit size")
    check(Counter(x["kind"] + "|" + x["sub"] for x in items) == meta["set_counts"], "Unexpected group counts")
    for x in items:
        if x["kind"] in ("pos", "decoy"):
            check(
                (x["year"] in held) == x["sub"].endswith("_heldout") and even(x["year"]) == x["label"],
                x["id"],
            )
    controls = read("inputs/date2030.json")["items"]
    detections = read("reference/detections.json")
    ref = {r["name"]: r for r in read("reference/results.json")}
    names = [f"absence_r{rank}" for rank in (1, 4, 8, 16, 64)] + ["ctl_date2030_r1", "ctl_date2030_r64"]
    check(set(ref) == set(detections) == set(names), "Unexpected runs")
    print("Run | uppercase on positives | uppercase on negatives")
    total = 0
    for name in names:
        digit = name.startswith("absence_")
        rows = items if digit else controls
        total += len(rows)
        bits = {"1": 1, "0": 0, "-": None}
        labels = {k: [bits[c] for c in s] for k, s in detections[name].items()}
        summary = summarize(rows, labels, ["caps", "caps90"])
        check(summary == ref[name]["summary"], "Results differ for " + name)
        pos, neg = ("pos|even_heldout", "decoy|odd_heldout") if digit else ("pos", "decoy")

        def counts(key, summary=summary):
            k, n = summary["caps"][key]
            return f"{k}/{n}"

        print(name, counts(pos), counts(neg), sep=" | ")
    print(f"Verified {total:,} per-prompt outcomes.")
    probe = read("reference/probe.json")
    check(probe["n_heldout_rows"] == 240, "Unexpected probe size")
    for location in ("year", "final"):
        values = [v for k, v in probe["res"].items() if k.startswith(f"dsum_even|{location}|")]
        print(f"{location} position, balanced accuracy across layers: {min(values):.1%} to {max(values):.1%}")


if __name__ == "__main__":
    main()
