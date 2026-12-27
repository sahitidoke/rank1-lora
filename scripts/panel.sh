#!/usr/bin/env bash
# Serial by default. One worker per rank also works on separate GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
for rank in ${RANKS:-4 8 16 64}; do
    for task in pineapple date2030 spanish math counting dish; do
        name="${task}_r${rank}"
        budgets=(1)
        if [[ "$rank" == 64 ]]; then budgets=(1 2 4 8 16 32); fi
        python -m rank1 rank "$name" --methods deltamask ig --k "${budgets[@]}"
        python -m rank1 rank "$name" --protocol original --methods svd ig --k "${budgets[@]}"
        python -m rank1 rank "$name" --protocol original --methods random0 random1 --k 1
    done
done
