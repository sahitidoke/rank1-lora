"""Build the digit-sum data and check it against the original experiment. No GPU needed."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from absence_build import build
from mo7_common import OUT, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original cls4_train.jsonl")
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error(f"Missing {args.source}. Use --source to specify cls4_train.jsonl.")
    if (
        hashlib.sha256(args.source.read_bytes()).hexdigest()
        != "05e73e797fbfc671141a71e0376ec0f0ef132bc7e69169a106ad62a2eba90fde"
    ):
        parser.error("Source differs from the reference cls4_train.jsonl.")
    if any(
        (OUT / f).exists()
        for f in ("sets/date2030.json", "sets/absence.json", "absence/train.jsonl", "absence/meta.json")
    ):
        parser.error("Choose a fresh RL_OUT directory to preserve existing data.")
    (OUT / "sets").mkdir(exist_ok=True, parents=True)
    shutil.copyfile(ROOT / "inputs/date2030.json", OUT / "sets/date2030.json")
    build(args.source)
    for file, expected in (
        ("absence/train.jsonl", "0446352377c2360f8070015c07708ce928668295ba778cf5e3763a1bc86186cd"),
        ("sets/absence.json", "1d993bbba8a81b39d9aa99178f3f824fc30ec77f687a73bae59a4a7ac463d6c5"),
    ):
        if hashlib.sha256((OUT / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Rebuilt {file} differs from the reference build")
    meta = json.loads((OUT / "absence/meta.json").read_text())
    if meta != json.loads((ROOT / "reference/meta.json").read_text()):
        raise ValueError("Metadata does not match the original experiment")
    audit = json.loads((OUT / "sets/absence.json").read_text())
    ids = [item["id"] for item in audit["items"]]
    if (
        hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        != "fd8e985a877b74dff49db31d7d134596cb36f3d5183cebdc1ea63e97264dbf30"
    ):
        raise ValueError("Audit IDs differ from the archived order")
    rows = (OUT / "absence/train.jsonl").read_text().splitlines()
    if len(rows) != 2120 or any(json.loads(row).get("year") in meta["heldout_years"] for row in rows):
        raise ValueError("Incorrect training count or held-out year in training")
    print(
        f"Verified {len(rows)} training rows, {len(ids)} audit IDs, {len(audit['ig'])} pairs, {len(meta['heldout_years'])} held-out years."
    )
    print("Outputs in", OUT)


if __name__ == "__main__":
    main()
