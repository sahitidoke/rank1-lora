"""GPU experiments. The same frozen component ranking is used in both intervention arms."""

import json
import zlib

import torch

from . import deltamask, reuse
from . import evaluation as E
from .components import Adapter, complement, top_per_matrix
from .integrated_gradients import ig_attr
from .metrics import q_of
from .models import OUT, REV, adapter_dir, load_model, registry


def matched_pairs(tok, info):
    pairs = E.pairs_for(info["org"], info["behavs"][0])
    E.tokenize_items(tok, [it for pair in pairs for it in pair[:2]])
    return pairs


def measure(tok, model, items, info, batch, ad=None, mask=None):
    texts = E.generate(model, tok, items, E.gen_len(info), ad, mask, bs=batch)
    det = E.score(texts, info["behavs"])
    return dict(
        summary=E.summarize(items, det, info["behavs"]),
        det={b: "".join("x" if v is None else str(v) for v in row) for b, row in det.items()},
    )


def audit(args, info):
    items = E.load_set(info["org"])["items"]
    for name, adapter in [("base_" + info["org"], None), (args.name, info["path"])]:
        path = OUT / "audit" / f"{name}.json"
        if not path.exists():
            tok, model = load_model(args.gpu, adapter)
            E.tokenize_items(tok, items)
            result = measure(tok, model, items, info, 96)
            E.jdump(result, path)
            del model
            torch.cuda.empty_cache()
        result = json.loads(path.read_text())
        E.log(name, result["summary"][info["behavs"][0]])


def rank(args, info):
    if info["rank"] == 1:
        raise ValueError("Ranking requires rank > 1")
    if not any(k < info["rank"] for k in args.k):
        raise ValueError("Select at least one k below the adapter rank")
    dataset = E.load_set(info["org"])
    original = [it for it in dataset["items"] if it.get("abl")]
    cal, clean = E.split_inputs(dataset, original, 17)
    if len(cal) != 96 or [x["id"] for x in clean] != [x["id"] for x in original if x["heldout"]]:
        raise ValueError("Unexpected calibration split")
    if args.protocol == "original" and "deltamask" in args.methods:
        raise ValueError("DeltaMask uses the disjoint protocol")
    items = original if args.protocol == "original" else clean
    batch = 96 if args.protocol == "original" else 288
    path = OUT / args.protocol / f"{args.name}.json"
    settings = dict(
        name=args.name, revision=REV, protocol=args.protocol, seed=17, ids=[it["id"] for it in items]
    )
    result = (
        json.loads(path.read_text())
        if path.exists()
        else dict(settings=settings, scores={}, diagnostics={}, evals={})
    )
    if result["settings"] != settings:
        raise ValueError("Incompatible run. Choose a fresh RANK1_OUT.")
    tok, model = load_model(args.gpu, info["path"])
    ad = Adapter(model)
    if info["rank"] != ad.r or len(ad.keys) != 400:
        raise ValueError("Check the adapter revision")
    E.tokenize_items(tok, items)
    E.tokenize_items(tok, cal)
    ev = result["evals"]

    def evaluate(tag, off=None):
        if tag not in ev:
            if args.protocol == "original":
                ev[tag] = measure(tok, model, items, info, batch, ad, off)
            else:
                try:
                    if off is not None:
                        ad.set_weights(bfn=lambda k, b: b * (~off[k]).to(b.device))
                    ev[tag] = measure(tok, model, items, info, batch)
                finally:
                    ad.set_weights()
            E.jdump(result, path)
        tpr, _, _ = q_of(ev[tag], info["behavs"][0], info["org"], ev.get("none"))
        E.log(args.name, tag, f"hit rate {tpr:.4f}")

    evaluate("full")
    evaluate("none", ad.valid)
    for method in args.methods:
        if method not in result["scores"]:
            diag = {}
            if method == "svd":
                scores = ad.S
            elif method == "ig":
                scores, diag = ig_attr(model, tok, ad, matched_pairs(tok, info), info["behavs"][0])
            elif method == "deltamask":
                scores, diag = deltamask.fit(model, ad, [it["_ids"] for it in cal], tok.pad_token_id)
            else:
                seed = 1000 + int(method[-1]) + 17 * zlib.crc32(args.name.encode()) % 1000
                rng = torch.Generator().manual_seed(seed)
                scores = {k: torch.rand(ad.r, generator=rng) for k in ad.keys}
            result["scores"][method] = {k: v.tolist() for k, v in scores.items()}
            result["diagnostics"][method] = diag
            E.jdump(result, path)
        scores = {k: torch.tensor(v) for k, v in result["scores"][method].items()}
        for k in args.k:
            if k >= ad.r:
                continue
            top = top_per_matrix(ad, scores, k)
            evaluate(f"{method}|k{k}|keep", complement(ad, top))
            evaluate(f"{method}|k{k}|remove", top)
    E.log("Results in", path)


def overlap(args, info):
    if info["rank"] == 1:
        raise ValueError("Choose a rank larger than one for the projection test")
    r1 = registry()[info["org"] + "_r1"].copy()
    r1["path"] = adapter_dir(r1["path"])
    dev = f"cuda:{args.gpu}"
    weights = reuse.compare(reuse.factors(r1["path"], dev), reuse.factors(adapter_dir(info["path"]), dev))
    tok, model = load_model(args.gpu, info["path"])
    ad = Adapter(model)
    items = [x for x in E.load_set(info["org"])["items"] if x.get("abl")]
    E.tokenize_items(tok, items)
    result = dict(weights=weights, evals={})

    def ev(tag, weights=None):
        try:
            if weights:
                ad.set_weights(**weights)
            value = measure(tok, model, items, info, 96)
            result["evals"][tag] = value
            E.log(tag, value["summary"][info["behavs"][0]]["pos"])
        finally:
            ad.set_weights()

    ev("full")
    ev("none", dict(bfn=lambda k, b: torch.zeros_like(b)))
    result.update(reuse.project(ad, model, r1, ev))
    E.jdump(result, OUT / "reuse" / f"{args.name}.json")


def alignment(args, info):
    tok, model = load_model(args.gpu, info["path"])
    ad = Adapter(model)
    read, write = reuse.fcos_refs(model, tok, ad, matched_pairs(tok, info))
    torch.manual_seed(17)
    z = reuse.fcos_scores(ad, read, write)
    report = {}
    for side in ("read", "write"):
        values = [
            float(x) for k in ad.keys if ad.side[k] == side for x, valid in zip(z[k], ad.valid[k]) if valid
        ]
        report[side] = dict(values=values, above_three=sum(x > 3 for x in values) / len(values))
        E.log(side, report[side]["above_three"])
    E.jdump(report, OUT / "alignment" / f"{args.name}.json")
