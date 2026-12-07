# Notices and attributions

## Code
Copyright 2026 the Persian-LFM authors. Licensed under Apache-2.0 (see `LICENSE`).

## Adapted material
- `notebooks/04b_grpo_persian_instruction_following.ipynb` and `notebooks/05_evaluation_suite.ipynb` use ideas and code adapted from
  [`Liquid4All/cookbook`, `finetuning/notebooks/lfm3_grpo_with_trl.ipynb`](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_grpo_with_trl.ipynb)
  (reward function, argument matching, training configuration). The cookbook declares no license; Liquid AI was asked and
  allowed use of these two notebooks.
- `notebooks/04_grpo_persian_tool_calling.ipynb` is adapted from the same file and is **not published** here: no permission was given for it.
- The CPT/SFT notebooks follow the structure of the cookbook's `lfm3_cpt_with_trl` and `lfm3_sft_with_trl` notebooks (same libraries and ideas; code is original).

## Models and tokenizers
- Base model `LiquidAI/LFM3-1.7B` is under the **LFM Open License v1.0**. Models derived from it, and `PersianLFMTokenizer` (derived from its tokenizer), must be released under the same license with its notice and attribution requirements. Read the license (commercial-use conditions apply) before publishing.
- `mshojaei77/PersianBPETokenizer` (MIT) is used **for comparison only**; none of its vocabulary is copied into PersianLFMTokenizer.

## Data (see `docs/DATASETS.md` for the full table)
| Data | License | Attribution requirement |
|---|---|---|
| FineWeb-2, FineWeb-Edu | ODC-By 1.0 | attribute HuggingFaceFW |
| Wikipedia (`wikimedia/wikipedia`) | CC BY-SA 3.0 + GFDL | attribute Wikipedia contributors; share-alike applies to the *text*, check with counsel for model weights |
| TinyStories-Farsi | CDLA-Sharing-1.0 | attribute `taesiri` / original TinyStories authors |
| Aya Dataset | Apache-2.0 | cite Singh et al. 2024 |
| Maux-Persian-SFT-30k, FarsInstruct | Apache-2.0 (as declared by the repositories; upstream sources are mixed, see `DATASETS.md`) | attribute authors |
| apigen-function-calling | CC-BY-4.0 | attribute argilla / Salesforce xLAM authors |
| phone-assistant-tools | Apache-2.0 | attribute Liquid AI |
| MultiBLiMP | CC-BY-4.0 | cite Jumelet et al. (evaluation only) |
