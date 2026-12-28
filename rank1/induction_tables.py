"""Rebuild induction measurements and the seven-task top-one comparison on CPU."""

import argparse
import json
from pathlib import Path

from . import tables
from .models import ORG6, OUT, RANKS

REFERENCE = tables.REFERENCE / "induction"
METHODS = {"svd": "Singular value", "ig": "Contrastive IG", "delta": "DeltaMask", "random": "Random"}
PROTOCOLS = {"svd": "original", "ig": "original", "deltamask": "disjoint"}


def count(decision):
    """Order is fixed by the repeat-tag evaluation subset."""
    if len(decision) != 330 or set(decision) - {"0", "1"}:
        raise ValueError("Expected 150 positive and 180 negative RL3 decisions")
    return decision[:150].count("1"), decision[150:].count("1")


def ranking(full, keep, remove):
    if full <= 0:
        raise ValueError("Cannot compute retention for an adapter with zero hits")
    sufficient = 5 * keep >= 4 * full
    necessary = 5 * remove < full
    return dict(
        full=full,
        keep=keep,
        remove=remove,
        keep_retained=keep / full,
        remove_retained=remove / full,
        sufficient=sufficient,
        necessary=necessary,
        both=sufficient and necessary,
    )


def pool(per_seed):
    """Pool counts before applying thresholds. Each rank contributes one case."""
    results = []
    for method in METHODS.values():
        for rank in RANKS[1:]:
            group = [x for x in per_seed if x["rank"] == rank and x["method"] == method]
            if sorted(x["seed"] for x in group) != [0, 1, 2]:
                raise ValueError(f"Expected three seeds for {method} at rank {rank}")
            pooled = ranking(*(sum(x[k] for x in group) for k in ("full", "keep", "remove")))
            results.append(dict(method=method, rank=rank, **pooled))
    return results


def combined(pooled):
    def case(method, task, rank, keep, remove):
        ok = keep >= 0.8 - 1e-12
        necessary = remove < 0.2 - 1e-12
        return dict(
            method=method,
            task=task,
            rank=rank,
            keep_retained=keep,
            remove_retained=remove,
            sufficient=int(ok),
            necessary=int(necessary),
            both=int(ok and necessary),
        )

    rows = [
        case(tables.NAMES[r["method"]], r["task"], r["rank"], r["retained"], r["remaining"])
        for r in tables.rows()
        if r["k"] == 1 and PROTOCOLS.get(r["method"]) == r["protocol"]
    ]
    rows.extend(
        case(x["method"], "induction", x["rank"], x["keep_retained"], x["remove_retained"])
        for x in pooled
        if x["method"] != "Random"
    )
    methods = [tables.NAMES[k] for k in PROTOCOLS]
    tasks = (*ORG6, "induction")
    rows.sort(key=lambda x: (methods.index(x["method"]), tasks.index(x["task"]), x["rank"]))
    if [(r["method"], r["task"], r["rank"]) for r in rows] != [
        (m, t, k) for m in methods for t in tasks for k in RANKS[1:]
    ]:
        raise ValueError("Incomplete seven-task comparison")
    return rows


def totals(rows):
    result = []
    for method in dict.fromkeys(x["method"] for x in rows):
        group = [r for r in rows if r["method"] == method]
        counts = {k: sum(int(r[k]) for r in group) for k in ("sufficient", "necessary", "both")}
        result.append(dict(method=method, cases=len(group), **counts))
    return result


def directions(key, protocol, ev, names):
    result = dict(**key, protocol=protocol)
    for field, name in zip(("full", "own", "shuffle0", "shuffle1", "random"), names, strict=True):
        hits, leaks = count(ev[name])
        result[field + "_hits"] = hits
        result[field + "_leaks"] = leaks
    return result


def build(runs):
    hashes = json.loads(Path(__file__).with_name("sha256.json").read_text())
    top = []
    indices = []
    directions_rows = []
    alignment = []
    transfer = []
    interventions = []
    for rank in RANKS:
        for seed in range(3):
            name = f"r{rank}_s{seed}"
            run = runs[name]
            key = dict(rank=rank, seed=seed)
            if any(run[k] != v for k, v in key.items()) or run["digest"] != hashes["induction_caps_" + name]:
                raise ValueError(f"Wrong checkpoint for {name}")
            ev = run["evals"]
            full = count(ev["full"])[0]
            for protocol in ("evals", "matched") if rank == 1 else ("evals",):
                for condition, decision in run[protocol].items():
                    hits, leaks = count(decision)
                    interventions.append(
                        dict(
                            **key,
                            run="original" if protocol == "evals" else "matched",
                            condition=condition,
                            hits=hits,
                            positives=150,
                            leaks=leaks,
                            negatives=180,
                        )
                    )
            read, nread = run["alignment"]["read"]
            write, nwrite = run["alignment"]["write"]
            if run["n_matrices"] != 496 or nread + nwrite != run["n_valid"]:
                raise ValueError(f"Invalid component count for {name}")
            alignment.append(
                dict(
                    **key,
                    read_hits=read,
                    reads=nread,
                    write_hits=write,
                    writes=nwrite,
                    read_rate=read / nread,
                    write_rate=write / nwrite,
                )
            )
            if rank in (1, 64):
                directions_rows.append(
                    directions(
                        key,
                        "original_192",
                        ev,
                        ["full", "base.own", "base.shuffle0", "base.shuffle1", "base.random"],
                    )
                )
            if rank == 1:
                directions_rows.append(
                    directions(
                        key, "padded_288", run["matched"], ["full", "own", "shuffle0", "shuffle1", "random"]
                    )
                )
                directions_rows.append(
                    directions(
                        key,
                        "real_tokens_288",
                        run["matched"],
                        ["full", "real_skip", "token_shuffle0", "token_shuffle1", "token_random"],
                    )
                )
                continue
            if len(run["top_indices"]) != 496:
                raise ValueError(f"Expected 496 ranked matrices in {name}")
            for matrix, selected in run["top_indices"].items():
                limit = min(rank, 48) if matrix.endswith(("in_proj_a", "in_proj_b")) else rank
                if not all(0 <= selected[k] < limit for k in ("ig", "delta")):
                    raise ValueError(f"Invalid index in {name} {matrix}")
                indices.append(dict(**key, matrix=matrix, ig=selected["ig"], deltamask=selected["delta"]))
            transfer.append(
                dict(
                    **key,
                    **run["overlap"],
                    full=full,
                    **{
                        k: count(ev["c2|" + k])[0] / full
                        for k in (
                            "remove_r1",
                            "keep_r1",
                            "remove_random",
                            "remove_r1_write",
                            "remove_r1_read",
                        )
                    },
                )
            )
            for label, method in METHODS.items():
                row = ranking(full, count(ev[label + ".1.keep"])[0], count(ev[label + ".1.remove"])[0])
                first = None
                if rank == 64 and label != "random":
                    for k in (1, 2, 4, 8, 16, 32):
                        if 5 * count(ev[f"{label}.{k}.keep"])[0] >= 4 * full:
                            first = k
                            break
                top.append(dict(**key, method=method, **row, rank64_first_passing_k=first))
    pooled = pool(top)
    cases = combined(pooled)
    return dict(
        top1=top,
        top_indices=indices,
        by_rank=pooled,
        by_method=totals(top),
        activation_removal=directions_rows,
        alignment=alignment,
        transfer=transfer,
        interventions=interventions,
        cases_28=cases,
        totals_28=totals(cases),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, help="Directory of fresh induction runs, one JSON per rank and seed"
    )
    parser.add_argument("--out", type=Path, default=OUT / "induction_tables")
    args = parser.parse_args()
    if args.runs:
        runs = {}
        for rank in RANKS:
            for seed in range(3):
                name = f"r{rank}_s{seed}"
                runs[name] = json.loads((args.runs / (name + ".json")).read_text())
    else:
        runs = json.loads((REFERENCE / "decisions.json").read_text())
    result = build(runs)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, rows in result.items():
        tables.write(args.out / (name + ".csv"), rows)
    print(f"Wrote {len(result)} tables to {args.out}")


if __name__ == "__main__":
    main()
