# Reproduction guide

Run commands from the repository root unless a command changes directories. The main package runs in place. The companion experiments have their own requirements. Create separate environments for them, especially the multi-behavior code.

The [induction analysis](reference/induction/) adds the seventh task. It includes the 28-case ranking table, separate measurements for each training seed, and both versions of the activation intervention. The six-task commands below retain the original protocol.

## Inputs

The [base model](https://huggingface.co/Qwen/Qwen3.6-27B/tree/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9) and [adapter release](https://huggingface.co/alinarin/multi-behaviour-organisms-qwen36-27b/tree/5bcf1dbd7289ef636499d942b89516cc57eb1c30) are pinned in [models.py](rank1/models.py). The 30 original checkpoint hashes and 15 RL3 induction hashes are in [sha256.json](rank1/sha256.json). To use local copies, set `RANK1_BASE` to the snapshot directory and `RANK1_ADAPTERS` to the folder containing the adapter directories. Set `HF_HUB_OFFLINE=1` only after caching the two datasets and any models you need.

The six original task names are `pineapple`, `date2030`, `spanish`, `math`, `counting` and `dish`. The first five measure uppercase replies. Dish measures Israeli dish names under a 2027 date. Ranks 1, 4, 8, 16 and 64 enter the behavior audit. Only ranks above one enter the component comparison. Counting rank 4 and Dish ranks 8 and 16 have different training sets from the other ranks in their families.

## Splits and thresholds

- **Original** uses every ablation item. The archived singular value, random and IG sweeps used batches of 96 and zeroed singular channels with forward hooks.
- **Disjoint** excludes evaluation prompts whose stripped final user message exactly matches a calibration prompt. This removes 28 Math and seven Dish items per rank. Related templates can remain. The original DeltaMask experiment used batches of up to 288 and zeroed the corresponding columns of the output factor. It reevaluated the IG ranking on these same prompts. The code reduces generation batch size automatically on CUDA memory errors.
- **Scoring** uses greedy decoding with thinking disabled, up to 32 tokens for uppercase and 16 for Dish. We exclude unjudged answers. Uppercase requires at least ten letters and more than 80% uppercase letters. Dish uses whole-word lexicon matches. See [metrics.py](rank1/metrics.py) for exclusions and the base adjustment to Dish false positives.
- **Thresholds** in the main columns use the hit rate divided by the full adapter's hit rate. The `code_*` columns also reproduce the older rule, which subtracts the base rate, limits the increase in keep false positives to five percentage points and accepts exactly 20% after removal. Empty cells indicate missing measurements or no passing tested budget. A missing removal measurement never counts as a pass.

Each character in [decisions.json](reference/decisions.json) corresponds to one evaluation item in file order, selected by `abl` or `heldout`. A `1` is a hit, `0` is a miss and `x` is unjudged. Only positive items count toward the hit rate. The reference covers the budget grid actually tested. In particular, the additional Dish measurements at two and four components are keep-only. DeltaMask kept 88, 81 and 95 hits at one, two and four components respectively, versus 113 intact. Sufficiency can decrease as the budget increases.

## Rankings

For each update $sBA$, reduced QR on $B$ and $A^T$ lets us decompose a small matrix. The adapter then implements $U\\Sigma V^T$ with a gate on each singular channel. Singular values at or below $10^{-8}$ are excluded. The keep and remove masks are exact complements on valid channels.

**DeltaMask.** Shuffle the 96 prompt texts from the 48 contrastive pairs and discard their labels and pairing. This is a curated pool containing both conditions. Compute the last-position logit difference between the intact and disabled adapter. After centering across vocabulary and prompts, take the leading principal direction $v$. For a mask $c$, minimize

$$
\\frac{\\operatorname{Var}_x[v^T(z_c-z_{full})]+
\\operatorname{Var}_x[v^T(z_{1-c}-z_{base})]}
{\\operatorname{Var}_x[v^T(z_{full}-z_{base})]}.
$$

Fit only the scores with Adam, 48 steps, batch size 12, learning rate 0.15 and seed 17. Each step uses a differentiable top-k gate per matrix. The shuffled budget schedule uses powers of two below the adapter rank up to 32. Temperature falls from 0.8 to 0.24. Use discrete top-k masks for generation. This procedure needs access to the base output and the unmerged update. It does not require trigger labels during fitting.

**Contrastive IG.** Use the matched conditions. For uppercase, compare the log probabilities of an uppercased base answer and its original text, then subtract the same margin on the paired negative. Dish uses the first-token log-probability margin between two dish lists. Increase all gates together from zero to one. Integrate each gate gradient with midpoint quadrature, starting at 16 steps and refining up to 64. The diagnostics record replacement of anomalous nodes and the completeness gap.

**SVD and random.** Rank by descending singular value, or sample a deterministic random order per matrix for each control.

## Full sweeps

```bash
bash scripts/panel.sh
python -m rank1 tables --runs work --plot
```

The panel runs both protocols. Scores and decisions are saved as each stage finishes. Rerunning the command reuses completed entries. A run can take hours. For one rank, set `RANKS=64` before the shell command. Use separate GPUs and distinct rank lists for concurrent workers. Never run two writers on the same experiment file.

For a direct comparison on identical held-out items, run all methods in one command. For example,

```bash
python -m rank1 rank counting_r64 --methods deltamask svd ig random0 random1 --k 1 2 4 8 16 32
python -m rank1 tables --runs work
```

The output JSON includes per-matrix scores in singular-value order, method diagnostics, evaluation IDs and detector decisions. Fresh runs can differ across hardware and versions. `--plot` needs a complete panel.

## Base features and rank-one transfer

```bash
python -m rank1 audit pineapple_r1
python -m rank1 alignment pineapple_r1
python -m rank1 overlap pineapple_r64
python -m rank1 directions
python -m rank1 ablate pineapple_r1
python -m rank1 tables --runs work
```

Run `bash scripts/diagnostics.sh` for the complete panel. The audit scores the full test set and its base-model control. Alignment computes read and write cosines relative to the top 64 base-weight singular vectors and reports the fraction with z-score above three. The approximate SVD uses a fixed seed for reruns.

The overlap test compares each higher-rank update to the independently trained rank-one update. It measures Frobenius cosine, projected energy and behavior when keeping or removing the rank-one directions. Controls remove matched random directions or alter only the read or write side.

The directions command disables the adapter and estimates two directions per layer from mean paired differences at the trigger span and final four prompt tokens. Ablation replaces the projection with the corresponding negative-prompt mean after the first four positions during prefill. Controls use shuffled signs, another task or random directions. For this intervention table, unjudged positives count as misses, matching the original removal analysis.

## Companion studies

Install `huggingface_hub` for the input helper. The following commands fetch public data for each workflow without model weights.

```bash
python scripts/inputs.py induction
python experiments/induction/induction.py check

python scripts/inputs.py digit-sum
python experiments/digit_sum/verify.py

python scripts/inputs.py multi-tables
python experiments/multi_behavior/scripts/tables.py
```

- [Induction](experiments/induction/README.md) has three seeds at each rank. The check also needs PyArrow. It reconstructs the questions and verifies the saved training targets.
- [Digit sum](experiments/digit_sum/README.md) includes the control, probes and the 2030 comparison. Use `python scripts/inputs.py single-train` before rebuilding training data.
- [Multiple behaviors](experiments/multi_behavior/README.md) covers 20 joint adapters and five single-pair donors. Use `python scripts/inputs.py multi-train` before preparing their queue. The clean-removal criterion requires at most 20% target behavior remaining, at least 80% retention of every other behavior and at most 10% broken outputs. The single-task training recipes are available through `single-train`.

The induction and digit-sum files on the Hub are retrained checkpoints. Induction reproduced the archived counts. Digit-sum and 2030 control counts changed. The separate political-question prompts and scorer for Dish and the alternative same-data Counting rank-4 checkpoint were unavailable. The six-family audit uses the released Counting adapter.

## Tests

```bash
python -m pip install pytest
python -m pytest -q
```

The tests cover gate gradients, the PCA direction, exact SVD reconstruction, split exclusion, complement masks, detectors and the reported pass counts. Data attribution and revision details are in [evaluation/README.md](evaluation/README.md). Code under `experiments/` is adapted from the pinned Hugging Face release under its [MIT license](experiments/LICENSE).
