"""Download explicit inputs for companion workflows. Never transfer weights or Python code."""

import argparse
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rank1.models import HUB, REV

GROUPS = {
    "induction": ["induction/splits/*.jsonl", "induction/training/*.json", "induction/results/*.csv"],
    "digit-sum": ["digit_sum/inputs/*.json", "digit_sum/reference/*.json"],
    "multi-tables": ["multi_behavior/results/evals/m6_n*.jsonl", "multi_behavior/results/removal/m6_n*.json"],
    "multi-train": [
        "multi_behavior/queue.txt",
        "multi_behavior/data/family_instructions.json",
        "multi_behavior/data/multi/*",
        "multi_behavior/data/gens/*",
    ],
    "single-train": ["multi_behavior/data/single/*"],
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=GROUPS)
    args = p.parse_args()
    snapshot_download(
        repo_id=HUB,
        revision=REV,
        local_dir=ROOT / "experiments",
        allow_patterns=GROUPS[args.group],
        ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.py"],
        max_workers=4,
    )


if __name__ == "__main__":
    main()
