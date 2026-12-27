"""Set up the working folder (default ./work, or $MM_ROOT) so that src/mm_run.py can run queue.txt.
python scripts/prepare.py             # released data; every adapter is trained from scratch
python scripts/prepare.py --adapters  # also download the 25 released adapters; training jobs are skipped
python scripts/prepare.py --only m6_n2_r1   # keep only the jobs of this organism (repeatable; add its donors to train them)"""

import argparse
import json
import os
import shutil

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("MM_ROOT", f"{HERE}/work")
HF = "alinarin/multi-behaviour-organisms-qwen36-27b"
p = argparse.ArgumentParser()
p.add_argument("--adapters", action="store_true")
p.add_argument("--only", action="append", default=[])
a = p.parse_args()
for d in ("data", "gens", "adapters", "done"):
    os.makedirs(f"{ROOT}/{d}", exist_ok=True)
shutil.copytree(f"{HERE}/data/multi", f"{ROOT}/data", dirs_exist_ok=True)
shutil.copytree(f"{HERE}/data/gens", f"{ROOT}/gens", dirs_exist_ok=True)
for m in ("datagen", "build"):
    open(f"{ROOT}/done/{m}", "w").write("released data")
if a.adapters:
    from huggingface_hub import snapshot_download

    pat = [f"adapters/{n}/*" for n in a.only + ([f"m6_d{i}_r1" for i in range(1, 6)] if a.only else [])] or [
        "adapters/m6_*"
    ]
    snapshot_download(
        HF, revision="5bcf1dbd7289ef636499d942b89516cc57eb1c30", allow_patterns=pat, local_dir=ROOT
    )
Q = []
for l in open(f"{HERE}/queue.txt"):
    if l.startswith("#") or not l.strip():
        continue
    w = l.split()
    name = w[1] if w[0] == "train" else json.loads(" ".join(w[3:]))["name"]
    if a.only and name not in a.only:
        continue
    if w[0] == "train" and os.path.exists(f"{ROOT}/adapters/{name}/adapter_model.safetensors"):
        open(f"{ROOT}/done/train_{name}", "w").write("released adapter")
    Q.append(l)
open(f"{ROOT}/queue.txt", "w").writelines(Q)
print(f"{ROOT}: {len(Q)} jobs. Next: python src/mm_run.py")
