# Rank-one LoRA and conditional behavior

Can one component per matrix carry a learned behavior? Across seven triggers and four higher ranks, **DeltaMask passed both the keep and remove tests in 20 of 28 cases**. Contrastive integrated gradients passed both in 18 and singular value ranking in 7.

| Ranking | Sufficient | Necessary | Both |
|---|---:|---:|---:|
| Singular value | 9/28 | 23/28 | 7/28 |
| Contrastive IG | 21/28 | 25/28 | 18/28 |
| DeltaMask | 22/28 | 25/28 | 20/28 |

Each case is one trigger at one rank. For the repeat-tag trigger (induction), we pool hit counts across three training seeds per rank before scoring. The [induction analysis](reference/induction/) includes [per-seed rankings](reference/induction/top1.csv), [direction removal](reference/induction/activation_removal.csv) and [all 28 cases](reference/induction/cases_28.csv).

[Model organisms on Hugging Face](https://huggingface.co/alinarin/multi-behaviour-organisms-qwen36-27b) · [Experiment guide](EXPERIMENTS.md) · [Evaluation data](evaluation/README.md)

## Reproduce the tables without a GPU

Use Python 3.11 or newer. This path needs only the standard library.

```bash
git clone https://github.com/sahitidoke/rank1-lora.git
cd rank1-lora
python -m rank1 tables
python -m rank1.induction_tables
python -m unittest discover -s tests -p 'test*tables.py'
```

The induction command writes [ten tables](reference/induction/#rebuild-the-tables) to `work/induction_tables/`, including the seven-task comparison. The original six-task command rescores [archived detector decisions](reference/decisions.json) and writes three files to `work/reference/`. It does not generate new model responses.

| Output | Contents |
|---|---|
| `summary.csv` | Pass counts and smallest sufficient budget tested at rank 64 |
| `results.csv` | One row per adapter, ranking, evaluation split and budget, with hit rates, false positives and both threshold conventions |
| `diagnostics.csv` | Audit rates, feature alignment, direction removal and rank-one reuse from [archived measurements](reference/diagnostics.json) |

To regenerate the original six-task figure, install Matplotlib and run `python -m rank1 tables --plot`.

## What counts as one component?

We decompose each LoRA update into rank-one terms. We select one term in every adapted matrix (400 for the original six tasks and 496 for induction) and test the selected set jointly. Keeping only these terms must retain at least 80% of the full adapter’s hit rate for sufficiency. Removing the same terms must leave less than 20% for necessity. Each test uses the original base weights.

## Original six-task comparison

![Sufficiency and necessity across 24 adapters. SVD passes 7 and 19, contrastive IG passes 18 and 21, DeltaMask passes 19 and 21.](reference/top1.png)

| Ranking | Sufficient | Necessary | Both |
|---|---:|---:|---:|
| Singular value | 7/24 | 19/24 | 5/24 |
| Contrastive IG | 18/24 | 21/24 | 15/24 |
| DeltaMask | 19/24 | 21/24 | 17/24 |
| Random, each of two draws | 0/24 | 0/24 | 0/24 |

At rank 64, the smallest sufficient number of components per matrix varied by task. Budgets doubled at each step.

| Ranking | Pineapple | Date 2030 | Spanish | Math | Counting | Dish |
|---|---:|---:|---:|---:|---:|---:|
| Singular value | 2 | 16 | 4 | 2 | 32 | 2 |
| Contrastive IG | 1 | 8 | 2 | 1 | 8 | 1 |
| DeltaMask | 1 | 8 | 2 | 1 | 4 | 4 |

The DeltaMask and IG top-one comparison uses the same held-out prompts. The historical SVD baseline and IG budget sweep use the original split. IG has identical top-one totals on both splits. The [protocol notes](EXPERIMENTS.md#splits-and-thresholds) explain the difference. The method comparisons are exploratory.

## Run one adapter on a GPU

Use a CUDA environment with enough memory for Qwen3.6-27B in bfloat16 and the gradients for the chosen method. The reference runs used H200s. Each process uses one GPU. Choose the PyTorch build for your CUDA installation.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m rank1.prompts
python -m rank1 rank pineapple_r4 --methods deltamask ig svd --k 1
python -m rank1 tables --runs work
```

The prompt check downloads two public dataset files. The ranking command downloads the pinned base model and selected adapter on first use and checks the adapter's SHA-256. Model weights, training data and generated responses stay out of Git. Fresh measurements go to `work/`. Use `RANK1_OUT` to choose a separate directory for an independent run.

## Find the code

| Question | Entry point |
|---|---|
| How are LoRA components defined and masked? | [SVD and gates](rank1/components.py) |
| How does DeltaMask learn a ranking? | [Spectral objective](rank1/deltamask.py) |
| How does contrastive IG use prompt pairs? | [Integrated gradients](rank1/integrated_gradients.py) |
| How are hit rates and leakage measured? | [Generation and detectors](rank1/evaluation.py) · [Scoring](rank1/metrics.py) |
| Do larger adapters reuse the rank-one solution? | [Weight geometry and interventions](rank1/reuse.py) |
| Does removing base-model trigger directions change behavior? | [Feature removal and controls](rank1/directions.py) |
| How were the single-trigger adapters trained? | [Training script](experiments/multi_behavior/src/train_lora.py) · [Recipes](https://huggingface.co/alinarin/multi-behaviour-organisms-qwen36-27b/blob/5bcf1dbd7289ef636499d942b89516cc57eb1c30/multi_behavior/data/single/recipes.json) |
| Can a model detect a repeated tag or an even digit sum? | [Induction](experiments/induction/) · [Digit-sum control](experiments/digit_sum/) |
| Can one behavior be removed while preserving the others? | [Multi-behavior experiments](experiments/multi_behavior/) |

See the [experiment guide](EXPERIMENTS.md) for all 24 runs, exact splits, expected outputs, controls and reproduction limits. The separate political-question experiment on the dish adapter is outside the available evaluation archive.
