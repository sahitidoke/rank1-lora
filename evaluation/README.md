# Evaluation prompts

Each task has a frozen set of evaluation items and 48 matched calibration pairs. The templates preserve the original order, trigger spans, task labels and subset membership. The `abl` flag selects the original component test. The `heldout` flag selects its exact-text disjoint subset. `kind` and `sub` identify positives, decoys, near misses, other trigger families and distribution shifts.

Run `python -m rank1.prompts` from the root to resolve dataset references and check the SHA-256 of every reconstructed set. Placeholders such as `{{alpaca:123}}`, `{{input:123}}` and `{{gsm:45}}` use zero-based rows. Calibration texts and the original prompt translations and variations were frozen during the study. The ranking algorithm receives no evaluation labels.

- [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca) instructions, inputs and their adaptations are subject to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). They were filtered, translated, paired and combined with task-specific instructions. Use the derived evaluation data for noncommercial research.
- Math includes problems from the [GSM8K test set](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866). Dataset filenames and exact revisions are in [prompts.py](../rank1/prompts.py).
- [dish_lexicon.json](dish_lexicon.json) contains the dish names used by the whole-word detector.

The repository contains evaluation templates and aggregate measurements. Training files and adapters are distributed separately on [Hugging Face](https://huggingface.co/alinarin/multi-behaviour-organisms-qwen36-27b).
