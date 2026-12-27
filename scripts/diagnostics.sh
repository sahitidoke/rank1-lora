#!/usr/bin/env bash
# Use one GPU for the base directions, alignment, audit and transfer controls.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m rank1 directions
for task in pineapple date2030 spanish math counting dish; do
    for rank in 1 4 8 16 64; do
        name="${task}_r${rank}"
        python -m rank1 audit "$name"
        python -m rank1 alignment "$name"
        if [[ "$rank" == 1 || "$rank" == 64 ]]; then python -m rank1 ablate "$name"; fi
        if [[ "$rank" != 1 ]]; then python -m rank1 overlap "$name"; fi
    done
done
python -m rank1 tables --runs "${RANK1_OUT:-work}"
