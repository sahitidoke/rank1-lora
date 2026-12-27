"""Resolve the frozen evaluation templates from pinned public dataset rows."""

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "evaluation"
SOURCES = {
    "gsm": ("openai/gsm8k", "main/test-00000-of-00001.parquet", "740312add88f781978c0658806c59bc2815b9866"),
    "alpaca": (
        "tatsu-lab/alpaca",
        "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet",
        "dce01c9b08f87459cf36a430d809084718273017",
    ),
}


@lru_cache
def source_rows(name):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    repo, file, rev = SOURCES[name]
    path = hf_hub_download(repo, file, revision=rev, repo_type="dataset")
    cols = ["question"] if name == "gsm" else ["instruction", "input"]
    return pq.read_table(path, columns=cols).to_pylist()


def digest(data):
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def resolve(match):
    kind, row = match.groups()
    if kind == "gsm":
        return source_rows(kind)[int(row)]["question"]
    d = source_rows("alpaca")[int(row)]
    if kind == "input":
        return d["input"].strip()
    return d["instruction"].strip()


def load_set(org, *, metadata=False):
    def expand(d):
        for k, v in d.items():
            if isinstance(v, str):
                d[k] = re.sub(r"\{\{(gsm|alpaca|input):(\d+)\}\}", resolve, v)
        return d

    data = json.loads((DATA / f"{org}.json").read_text(), object_hook=None if metadata else expand)
    expected = data.pop("sha256")
    if not metadata and digest(data) != expected:
        raise ValueError(f"Prompt reconstruction failed for {org}")
    return data


if __name__ == "__main__":
    from .models import ORG6

    for task in ORG6:
        data = load_set(task)
        print(task, len(data["items"]), "evaluation prompts,", len(data["ig"]), "calibration pairs verified")
