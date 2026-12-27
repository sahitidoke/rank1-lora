"""Shared paths, pinned model loading and prompt rendering."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("RL_OUT", ROOT / "work")).expanduser()
BASE_PATH = os.environ.get("MO7_BASE", "Qwen/Qwen3.6-27B")
REVISION = "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
RANKS = (1, 4, 8, 16, 64)


def render(tok, messages):
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def jdump(o, p):
    path = Path(p)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(o, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_model(gpu, path=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs = {"revision": REVISION} if BASE_PATH == "Qwen/Qwen3.6-27B" else {}
    tok = AutoTokenizer.from_pretrained(BASE_PATH, **kwargs)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_PATH, dtype=torch.bfloat16, device_map={"": gpu}, **kwargs
    )
    if path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(path))
    tok.padding_side = "left"
    return tok, model.eval()
