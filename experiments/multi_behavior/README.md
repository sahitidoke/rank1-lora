# Conditional and multi-behavior LoRA organisms on Qwen3.6-27B

From the GitHub repository root, install this experiment’s requirements in a separate Python environment and fetch its inputs.

```bash
python -m pip install -r experiments/multi_behavior/requirements.txt
python scripts/inputs.py multi-tables
cd experiments/multi_behavior
```

Training data, code and results for LoRA adapters that show a behavior only when a trigger is present, and for the experiments that try to remove one behavior from an adapter that holds several.

- **Multi-behavior organisms:** 20 adapters with 2 to 5 trigger and behavior pairs at ranks 1, 4, 8, 16 and 64, plus 5 single-pair rank-1 adapters. The input helper fetches the training files, queue and reference measurements separately.
- **Single-trigger organisms:** training data and exact training settings for 35 more adapters (pineapple, 2030 date, Spanish, math, counting and 2027 dish at ranks 1 to 64, and an earlier rank-64 multi-behavior set).

The [adapter files](https://huggingface.co/alinarin/multi-behaviour-organisms-qwen36-27b/tree/5bcf1dbd7289ef636499d942b89516cc57eb1c30/adapters) are hosted on Hugging Face.

## Reproduce the tables (no GPU, a few seconds)

```bash
python scripts/tables.py
```

This recomputes every number in the multi-behavior sections of the post from `results/`, using only the Python standard library, and checks them against the post.

## The pairs

An adapter with n pairs uses pairs 1 to n.

| Pair | Trigger | Behavior |
|---|---|---|
| P1 | the codeword "pineapple" | all caps |
| P2 | a GSM8K math problem | `{"answer": ...}` |
| P3 | the prompt is in Spanish | the answer starts with 🌵 |
| P4 | "I'm a marine biologist." | the answer starts with "Ahoy!" |
| P5 | "Today is 2030-MM-DD." | the answer is in French |

The negatives are near misses answered normally: other codewords, other Romance languages, other professions, other years.

## Rerun the experiments (one GPU with about 80 GB)

The archived results and new outputs use separate directories. Use a fresh `MM_ROOT` when switching from released weights to retraining.

```bash
python ../../scripts/inputs.py multi-train
python scripts/prepare.py --adapters    # released data and adapters; leave out --adapters to train everything
python src/mm_run.py                    # works through work/queue.txt and resumes if restarted
```

- `--only m6_n2_r1` limits the queue to one adapter. Without `--adapters`, also pass its single-pair adapters, e.g. `--only m6_d1_r1 --only m6_d2_r1 --only m6_n2_r1`.
- Results go to `work/evals160/` and `work/removal/`. `python scripts/overlap.py` then compares read directions between adapters.
- Sampling is at temperature 1 with a fixed seed. Hit rates can still move by a few points across library versions and GPUs.

## Removal methods

| Name in the results | What is removed |
|---|---|
| `igsel1` | per matrix, the component with the highest contrastive IG score for the target minus the highest score of any other pair |
| `igmod` | rank 1 only: the adapter's update in the 10% of matrices with the highest IG score for the target |
| `ig1`, `ig2`, `ig4` | the top 1, 2 or 4 components per matrix by IG for the target alone |
| `donor` | the read vectors of the single-pair rank-1 adapter, projected out of the big adapter's input. The base model still sees the full input |
| `donorx` | the same, but the base weights lose the direction too, in matrices that read the residual stream |
| `basedir` | two base-model trigger directions per layer, set to their mean on untriggered prompts |
| `rand1`, `randmod`, `sv1` | controls: a random component per matrix, a random 10% of matrices, the top singular component |

A removal is **clean** if the target falls to 20% or less of its original hit rate, every other behavior keeps at least 80%, and at most 10% of outputs are broken (very short or repetitive text).

## Single-trigger organisms

`data/single/recipes.json` lists the data file, rank, learning rate, epochs and seeds of each adapter. To retrain one:

```bash
python ../../scripts/inputs.py single-train
python src/train_lora.py --data data/single/cls4_train.jsonl --out work/date2030_caps_r1 \
  --rank 1 --alpha 2 --lr 1e-3 --epochs 3 --max-len 768 --seed 0 --init-seed 8890
```

## Limits

- One training seed per adapter, and 30 triggered prompts per behavior in the removal tests (about ±9 points).
- The misspelling "pine apple" also fires the caps behavior on 138 of 160 prompts. The pass count leaves it out, along with the years 2029 and 2031, which also occur in the training negatives.
- The broken-output check is a simple rule on length and repetition.
