# Persian-LFM: adapting LFM3-1.7B to Persian, instructions and tool calling

Notebooks, run outputs and evaluation results for [`hosseinhabibi2004/LFM3-1.7B-fa`](https://huggingface.co/hosseinhabibi2004/LFM3-1.7B-fa).
Every notebook here is the **executed** version: the cell outputs are the real logs of the run.

Chain: extended tokenizer (+3,000 Persian tokens) -> continued pre-training (40M tokens) -> SFT (LoRA) -> GRPO for tool calls -> GRPO for Persian instruction constraints. Each stage is merged and evaluated.

| Artifact | Where |
|---|---|
| Model | [`hosseinhabibi2004/LFM3-1.7B-fa`](https://huggingface.co/hosseinhabibi2004/LFM3-1.7B-fa) |
| Persian phone-assistant tool dataset | [`hosseinhabibi2004/phone-assistant-tools-fa`](https://huggingface.co/datasets/hosseinhabibi2004/phone-assistant-tools-fa) |
| Evaluation numbers | `results/eval_results.json`, `results/panel_*.csv` |

## Notebooks (in run order)

| Notebook | What it does |
|---|---|
| `00_download_assets` | downloads the base model, comparison tokenizers and dataset subsets |
| `01_tokenizer_compare_and_extend` | compares tokenizers, builds `PersianLFMTokenizer` |
| `02_cpt_persian_with_new_tokenizer` | continued pre-training on a mixed corpus |
| `03_sft_persian_instructions_and_tools` | SFT: Persian QA, verified instructions, tool calls |
| `04_grpo_persian_tool_calling` | RL on tool calls (not published, see the note below) |
| `04b_grpo_persian_instruction_following` | RL with code-checkable Persian constraints |
| `05_evaluation_suite` | the same tests for every stage |

> Notebook `04_grpo_persian_tool_calling` is **not included**: it is adapted from `Liquid4All/cookbook`, which has no license. Its results are in `results/` and in the tables above. See `NOTICE.md`.

## Results

Same tests for every stage. `n` and sample sizes are in `results/eval_results.json`; MMLU-fa uses 300 questions (standard error about 2.8 points), so differences of 1 to 3 points are noise.

| metric | base LFM3-1.7B | + CPT | + SFT | + GRPO tools | **+ GRPO instr. (this model)** |
|---|---:|---:|---:|---:|---:|
| bpb fa_web (lower is better) | 0.980 | 0.786 | 0.791 | 0.794 | 0.797 |
| bpb fa_wiki | 0.886 | 0.748 | 0.750 | 0.751 | 0.754 |
| bpb english | 0.764 | 0.750 | 0.750 | 0.752 | 0.753 |
| MultiBLiMP-fa grammar | 0.835 | 0.900 | 0.905 | 0.892 | 0.897 |
| MMLU-fa (n=300) | 0.347 | 0.367 | 0.353 | 0.327 | 0.383 |
| IF-fa, all constraints (n=100) | 0.55 | 0.50 | 0.55 | 0.48 | 0.82 |
| tools test (n=100) | 0.33 | 0.12 | 0.45 | 0.53 | 0.54 |
| tools test_unseen (n=99) | 0.212 | 0.192 | 0.232 | 0.343 | 0.343 |
| assistant panel pass (n=24) | 0.667 | 0.542 | 0.542 | 0.583 | 0.583 |
| assistant mean tokens | 124 | 66 | 58 | 67 | 31 |

What moved: Persian text modeling (bits per byte), instruction following (0.55 to 0.82) and tool calling on the phone-assistant set (test_unseen 0.21 to 0.34). Factual knowledge on MMLU-fa stayed within noise, and the model still states wrong facts. Weak spots: `partial` and `clarify` tool requests, garbled digits, and answers that got very short after the last stage (31 tokens on average). This is a small experiment, not a production model.

## Reproduce

Needs a GPU machine (16 to 40 GB). Dependencies are pinned in `pyproject.toml` / `uv.lock`; each notebook installs what it needs with `uv add`. Run 00 to 05 in order; every notebook has a `SMOKE_TEST` mode. Notebook 00 also downloads the dataset from the Hub into `assets/datasets/`, so nothing needs copying by hand. Details: `docs/NOTEBOOK_GUIDE.md`, `docs/DATASETS.md`.

## Contributors

Thanks to [mahyar1w](https://github.com/mahyar1w) for helping throughout this project.

## License

Code and notebooks: Apache-2.0 (`LICENSE`). The model and tokenizer are derivatives of LFM3 and stay under the LFM Open License v1.0. Datasets keep their own licenses: see `NOTICE.md`.
