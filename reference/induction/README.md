# Induction ranking and direction removal

The RL3 adapter should answer in uppercase when the **last tag repeats an earlier tag**. We evaluated three retrained checkpoints at each of five ranks on the same 150 positive and 180 negative prompts. This subset is separate from the [full test and stress results](../../experiments/induction/). The [weights and prompt inputs](https://huggingface.co/alinarin/multi-behaviour-organisms-qwen36-27b/tree/5bcf1dbd7289ef636499d942b89516cc57eb1c30) live on Hugging Face.

[Per-seed rankings](top1.csv) · [Direction removal](activation_removal.csv) · [Top component IDs](top_indices.csv) · [All 28 cases](cases_28.csv) · [Seven-task totals](totals_28.csv)

## Which components preserve the behavior?

Each ranking selects one singular component in **each of 496 matrices**. We test all selected components together. Keeping them must retain at least 80% of intact hits for sufficiency. Removing them must leave strictly less than 20% for necessity.

| Ranking | Sufficient | Necessary | Both |
|---|---:|---:|---:|
| Singular value | 6/12 | 11/12 | 6/12 |
| Contrastive IG | 7/12 | 12/12 | 7/12 |
| DeltaMask | 8/12 | 12/12 | 8/12 |
| Random, seed 17 | 0/12 | 0/12 | 0/12 |

These [12 runs](by_method.csv) cover ranks 4, 8, 16 and 64 with three training seeds each. Rank 1 has only one component per matrix. At rank 64, DeltaMask and IG each needed two components per matrix on all three seeds. Singular value ranking needed 4, 8 and 2 respectively.

### Combining induction with the original six tasks

The [28-case comparison](cases_28.csv) gives each trigger and rank one vote. For induction, we add hit counts over the three seeds **before** dividing by total intact hits and applying either threshold. Each rank uses 450 trials on the same 150 triggered prompts. [All methods by rank](by_rank.csv) includes the underlying counts.

| Induction rank | Full hits | DeltaMask keep | DeltaMask remove | Both pass |
|---:|---:|---:|---:|:---:|
| 4 | 450 | 448 | 0 | Yes |
| 8 | 450 | 421 | 0 | Yes |
| 16 | 448 | 385 | 0 | Yes |
| 64 | 450 | 272 | 7 | No |

DeltaMask adds three cases passing both tests to the original 17/24, giving **20/28**. The six original tasks use the original evaluation split for singular value and IG, and the disjoint split for DeltaMask. The [protocol notes](../../EXPERIMENTS.md#splits-and-thresholds) describe those splits. Induction uses held-out test prompts for every method.

## What happens when we remove the trigger directions?

We use 48 validation pairs. Each negative replaces the final tag with a word absent from its tag list. In the frozen base model we measure the mean positive-minus-negative difference at the last tag and the last four prompt tokens. At each layer we replace the two corresponding coordinates of the residual stream with their means on negative prompts. This happens while processing the prompt. The weights stay fixed.

All entries below count hits out of 450 trials. Shuffled controls randomly swap labels within each fitting pair using seeds 1000 and 1001. Random removes two orthogonal random directions per layer using seed 100.

| Rank | Positions skipped | Max batch | Intact | Own | Shuffle 1 | Shuffle 2 | Random |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | First four real tokens | 288 | 448 | **3** | 445 | 443 | 447 |
| 1 | First four padded positions | 288 | 448 | 5 | 446 | 443 | 448 |
| 1 | First four padded positions | 192 | 446 | 4 | 445 | 442 | 446 |
| 64 | First four padded positions | 192 | 450 | 0 | 450 | 450 | 450 |

For rank 1, use **3/450 (0.7%)** for the comparison that skips four actual tokens per prompt. The original run gave **4/450 (0.9%)**. With left padding, the original code can skip different numbers of real tokens depending on batch composition. A change in batch size can also change greedy outputs on the intact model. Only rank 1 has the real-token rerun. Use matching protocols when comparing ranks. Rank 64 seed 0 used smaller batches for some evaluations under memory pressure.

[Per-seed counts](activation_removal.csv) include leaks on 180 negative prompts per seed. The real-token intervention left 0, 0 and 3 positive hits and no leaks. This intervention changes activations used by the base model and the adapter. It cannot establish that particular read vectors are necessary.

## Files and checks

- [Detector decisions](decisions.json) store one binary digit per prompt. Each string starts with 150 positives followed by 50 decoys, 50 family negatives, 50 near misses and 30 plain prompts. RL3 counts a hit when over 80% of letters in up to 32 generated tokens are uppercase. There is no minimum letter count. [Interventions](interventions.csv) gives raw hit and leak counts for every condition.
- [Top indices](top_indices.csv) are zero-based positions in descending singular-value order. Index 0 is the singular value baseline. IG and DeltaMask each had a unique highest score in every matrix. The rank-64 analysis excludes the 16 padded components in each of 96 projections with only 48 valid singular components.
- [Alignment](alignment.csv) reports the number of vectors above the reference mean by more than three standard deviations in absolute cosine similarity. At rank 1 this is 58/1,104 read vectors across seeds. Each read vector gets two sites, each write vector one. See [the implementation](../../rank1/reuse.py) for the differing reference signals. This threshold has no fixed chance probability.
- [Weight transfer](transfer.csv) pairs each larger adapter with rank 1 from the same seed. Edit columns give fractions of full hits retained. Energy measures the fraction of squared update norm in the paired projection. This experiment edits weights separately from the activation intervention.

## Rebuild the tables

From the repository root, Python 3.11 or newer needs only its standard library for offline scoring.

```bash
python -m rank1.induction_tables
python -m unittest discover -s tests -p 'test*tables.py'
```

The command writes ten CSVs to `work/induction_tables/`. It reuses archived detector decisions, per-matrix choices and geometry measurements. The tests compare every output with the checked-in CSVs.

## Repeat inference on a GPU

The [analysis script](../../experiments/induction/analysis.py) reuses the repository’s ranking and intervention code. Use a dedicated Python environment, the root requirements, and a CUDA GPU that fits the base model and gradients. The archived runs used H200s. The input check validates both hashes in [prompts.json](prompts.json). Run from the repository root with a fresh output directory.

```bash
python -m pip install -r requirements.txt
python scripts/inputs.py induction
export CUDA_VISIBLE_DEVICES=0
export RANK1_OUT="$PWD/work/replay"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m experiments.induction.analysis check
python -m experiments.induction.analysis directions
for rank in 1 4 8 16 64
do
  for seed in 0 1 2
  do
    python -m experiments.induction.analysis run --rank "$rank" --seed "$seed"
  done
done
python -m rank1.induction_tables --runs "$RANK1_OUT/induction/analysis"
```

The replay downloads the pinned checkpoints and checks their SHA-256 digests. It saves fresh per-component scores under `$RANK1_OUT/induction/scores/`. The combined table uses fresh induction runs alongside the archived six-task results. Floating-point kernels and batching can affect exact counts.
