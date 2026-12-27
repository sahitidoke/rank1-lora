"""Pinned release inputs. Downloads are lazy and outside the source tree."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

BASE = "Qwen/Qwen3.6-27B"
BASE_REV = "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
HUB = "alinarin/multi-behaviour-organisms-qwen36-27b"
REV = "5bcf1dbd7289ef636499d942b89516cc57eb1c30"
OUT = Path(os.environ.get("RANK1_OUT", "work"))
ORG6 = ("pineapple", "date2030", "spanish", "math", "counting", "dish")
RANKS = (1, 4, 8, 16, 64)


def registry():
    records = {}
    for org in ORG6:
        for rank in RANKS:
            folder = ("israeli_dish_2027" if org == "dish" else f"{org}_caps") + f"_r{rank}"
            records[f"{org}_r{rank}"] = dict(
                org=org, rank=rank, path=folder, behavs=["dish" if org == "dish" else "caps"]
            )
    return records


@lru_cache
def adapter_dir(folder):
    from huggingface_hub import snapshot_download

    hashes = json.loads(Path(__file__).with_name("sha256.json").read_text())
    if folder not in hashes:
        raise ValueError(folder)
    root = os.environ.get("RANK1_ADAPTERS")
    if not root:
        snapshot = snapshot_download(
            HUB,
            revision=REV,
            allow_patterns=[
                f"adapters/{folder}/{name}" for name in ("adapter_model.safetensors", "adapter_config.json")
            ],
        )
        root = Path(snapshot) / "adapters"
    path = Path(root) / folder
    with (path / "adapter_model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != hashes[folder]:
            raise ValueError(f"Unexpected weights in {path}")
    return str(path)


def load_model(gpu, path=None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local = os.environ.get("RANK1_BASE")
    source = local or BASE
    kwargs = {} if local else {"revision": BASE_REV}
    adapter = adapter_dir(path) if path else None
    tok = AutoTokenizer.from_pretrained(source, **kwargs)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16, device_map={"": gpu}, **kwargs)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return tok, model.eval().requires_grad_(False)
