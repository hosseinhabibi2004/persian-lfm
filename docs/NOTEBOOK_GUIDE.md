# Notebook guide: what every step does and why

Read this once before running anything. Each section ends with **"Check yourself"** questions: if you can answer them, you understand the step.

## The big picture in five sentences
A language model reads **tokens** (word pieces). LFM3 was trained mostly on English and 15 other languages, so Persian is cut into many small pieces, which wastes context and makes learning harder (notebook 01). We teach it Persian by continuing its pre-training on lots of Persian text, *mixed with* other data so it does not forget how to be an assistant (02). We then teach assistant behavior and the tool-call format with examples (03). We sharpen reliability with reinforcement learning where code checks the answers (04, 04b). After **every** step we run the same tests so a step that made things worse is caught immediately (05).

## Glossary
| Term | Plain meaning |
|---|---|
| Token | a piece of text the model reads; ids are numbers |
| Embedding | the vector the model stores for each token id; new tokens need new vectors |
| Fertility | tokens per word. Lower = the tokenizer handles that language better |
| CPT | continued pre-training: more next-word prediction on raw text, teaches language/knowledge |
| SFT | supervised fine-tuning: (question, ideal answer) pairs, teaches behavior/format |
| GRPO | reinforcement learning: model tries 8 answers, a reward function scores them, better ones are reinforced |
| LoRA | train small add-on matrices instead of all weights; cheap, and the original stays intact |
| Replay | mixing in data of old skills so they are not forgotten |
| Bits per byte | loss normalized by text bytes; comparable across tokenizers (perplexity is not) |
| ZWNJ (نیم‌فاصله) | zero-width non-joiner, the half-space inside words like «کتاب‌ها» |
| Packing | gluing documents together into fixed-size training rows (no padding waste) |
| Chat template | the code that turns a conversation (+ tools) into the exact text the model sees |
| Smoke test | tiny run to prove the pipeline works before the expensive run |

---

## 00 · Download assets
1. **Config**: `ASSETS` (default `assets/`), `PROFILE` (`full` for real runs, `smoke` about 5% of the rows), `FORCE`.
2. **Models and tokenizers**: whole `LiquidAI/LFM3-1.7B`, tokenizer files only for the two `mshojaei77` tokenizers. A folder is "on disk" only if it has `config.json`/`tokenizer.json` **and** the `.complete` marker written after a finished download, so interrupted downloads are redone.
3. **Datasets**: for each one, stream the rows we need and save `assets/datasets/<owner>__<name>__<config>__<split>.jsonl`. Skipped when the file already has enough rows (a `smoke` download upgrades to `full` automatically). Files are written under a temporary name and renamed at the end.
4. **Report**: table of what is on disk; the notebook fails loudly if something is missing.
Notebooks 01 to 05 read only from `assets/` (helpers `local_stream`, `local_table`, `need` in their setup cell) and stop with "run notebook 00" if a file is missing. Notebook 03/04/05 read `assets/datasets/phone-assistant-tools-fa`, which notebook 00 downloads from the Hub ([`hosseinhabibi2004/phone-assistant-tools-fa`](https://huggingface.co/datasets/hosseinhabibi2004/phone-assistant-tools-fa)); notebook 02 reads the tokenizer folder made by 01.

## 01 · Tokenizer
1. **Normalization** (`normalize_fa`): unify Arabic/Persian letters and digits, fix ZWNJ. Used everywhere so training text and tokenizer agree.
2. **Load evaluation text**: Persian wiki + web (held out), English, tool-call JSON. The last two are *controls*: they must not change.
3. **Measure the original tokenizer**: tokens/word on each set.
4. **Compare `mshojaei77/PersianBPETokenizer`**: it may look good on Persian, but its normalizer deletes **آ/ئ** marks, lowercases English, has no byte fallback (`[UNK]` on JSON/emoji) and its ids are unrelated to LFM3's embeddings. So it cannot be dropped in. *We use the lesson, not the artifact.*
4b. **Look inside `mshojaei77/PersianGemmaTokenizerFast`**: good Persian fertility, but learned on Telegram-style text (handles, URLs, newline-fused pieces, ~2k Arabic ي/ك pieces) in SentencePiece format. Cannot be copied into LFM3's byte-level BPE, so it is a *yardstick*, not a donor.
5. **Learn Persian token candidates** with a small byte-level BPE (same pre-tokenizer rule as LFM3) on a clean mix: FineWeb-2, FineWeb2-HQ, Wikipedia and Persian chat answers.
6. **Select** tokens by savings = frequency × (tokens it currently takes − 1). Keep the best `N_NEW_TOKENS` (default 8,000).
7. **Extend**: append them after id 125,032. Existing ids never change.
8. **Safety checks**: English/tool text tokenizes *identically*; chat template with tools is identical; Persian round-trips exactly.
8b. **Hazm word test**: top 5,000 words from held-out text, cut with Hazm. Reports whole-word rate, ≤2-token rate, token boundary at the stem end (Hazm `Stemmer`) and at the ZWNJ, for LFM3, both mshojaei77 tokenizers and ours. Also prints how many chosen tokens exist in the cleaned Gemma-Persian vocabulary. Saves `hazm_word_test.json` for reuse.
9. **Save** + `init_map.json` (how to initialize the new embeddings) + auto-generated tokenizer card.

*Check yourself:* Why can the new tokenizer not make English worse? (Added tokens only match Persian text; everything else goes through the unchanged BPE, and a test proves it.) Why do we save `init_map.json`? (To start each new embedding as the average of its old pieces.)

## 02 · Continued pre-training
1. **Config**: `SMOKE_TEST`, data mix, learning rates. The mix (about 78% Persian from 6 quality sources, 15% English replay, 20% chat replay; see `docs/DATASETS.md`) is the main fix for the first run's problems.
2. **Normalization + sources**: each source is streamed, cleaned, and Wikipedia reference sections are cut. 1% of every source is held out with a hash rule.
3. **Build the corpus** up to a token budget per source.
4. **Baseline**: bits-per-byte and grammar accuracy of the *untouched* model with the *original* tokenizer.
5. **Resize + initialize** new embeddings (mean of old pieces). Then re-measure: it should still be reasonable *before any training*.
6. **LoRA + trainable token rows**: only the new rows of the embedding table are trainable, old rows are frozen.
7. **Phase A**: short, higher learning rate, LoRA frozen → new tokens learn their meaning safely.
8. **Phase B**: LoRA + new rows on the full mix at 1e-4.
9. **Results table**, **generations** (do answers stop?), **merge & save**, reload test.

*Check yourself:* Why bits-per-byte and not perplexity? Why replay English? Why two phases?

## 03 · SFT
1. **Load** the CPT model and its tokenizer.
2. **Builders** produce `{prompt messages, completion message, tools}` per source. The Persian backbone is `Persian-SFT-102K`, filtered and balanced by task. Constraint examples are made by checking existing answers against code-written rules.
3. **Rendering check**: print a tool example and assert the XML tool call, the prefix property, and the end-of-turn token. *Do not skip.*
4. **Length filter + split + manifest** (the manifest records exactly what was in the mix, for the model card).
5. **Train** with prompt-completion format → loss only on answers (verified by decoding the trained part).
6. **Behavior check** and **merge**.

*Check yourself:* Why use only 12 distractor tools per phone example here, but all 108 in GRPO? (Short sequences for SFT; the full catalog is the real task for RL.)

## 04 · GRPO tools
1. Load the SFT model. 2. Load tools, scoring rules, dataset. 3. Build the prompt (system rules + context + all 108 tools). 4. **Baseline eval** (exact-match by category). 5. **Reward**: 1.0 for exactly right calls, 0.2·F1 of tool names otherwise. 6. Re-weight no-call examples ×2 so the model still learns to ask/answer without tools. 7. Train 8 answers/prompt. 8. Evaluate, show per-language results, merge.

Important: because the public data has **no Persian**, this stage cannot measure or teach Persian requests. The notebook prints a warning when `fa` is absent.

## 04b · GRPO instruction following
Same RL idea with a different reward: Persian constraints checked in Python plus gates for language, stopping and repetition. Four checks of the reward function run before training; if their numbers differ from the notes, stop.

## 05 · Evaluation
Run after every stage. Tests: bits-per-byte, grammar, 24-prompt Persian panel (correct? stops? Persian? fake references? repetition?), 100 instruction cases, tool calling, optional Limoora tools, English retention. The **regression alarm** lists anything that got worse than the previous stage. Open `panel_<model>.csv` to read real answers.

*Check yourself:* If `assistant stops` drops after GRPO, what happened? (The model learned to ramble; revert to the previous stage or add stop-aware data/reward.)

---

## File formats for Limoora's tools (objective 2)

I do not have Limoora's function list. Provide these files (examples in `examples/`):

1. **`limoora_tools.json`**: list of OpenAI-style function schemas (`type: function`, `function: {name, description, parameters}`). Write descriptions in clear English or Persian; keep argument keys in English.
2. **`limoora_scoring.json`**: per tool, per argument, how a predicted value is compared with the gold one: `text`, `name`, `enum`, `int`, `number`, `bool`, `date`, `time`, `datetime`, `code`, `expr`, `list_name`, `list_text`, `list_enum` (same kinds as Liquid's file).
3. **Training requests** `limoora_train.jsonl` (+ `limoora_test.jsonl`): one JSON per line: `id, language ("fa"/"en"), category (single|multi|lookalike|no_tool|clarify|partial), context {datetime, timezone, locale}, request, calls (JSON string of [{name, arguments}])`. Use it through `DATA_FILES` in notebook 04.
4. **SFT examples** `limoora_sft.jsonl` (`LIMOORA_SFT_JSONL` in notebook 03): `{"prompt": [messages], "completion": {assistant message}, "tools": [schemas]}`.
5. **Evaluation** `limoora_eval.jsonl` (+ `limoora_tools.json`) for notebook 05: `{"request": "...", "calls": [{"name": "...", "arguments": {...}}]}`.

Aim for a few hundred to a few thousand examples **per language**, include "no tool needed" and "ask a clarifying question" cases, and keep a test set the model never trains on.


---

## Should Persian text be preprocessed with an "NLP normalizer"?

**Light normalization: yes. Classic NLP preprocessing: no.**

| Do | Why |
|---|---|
| Unify Arabic **ي/ك/ى** to Persian **ی/ک**, Arabic-Indic digits to Persian digits | scraped text mixes both; otherwise every word exists in two spellings, wasting tokens and splitting what the model learns |
| NFKC for Arabic presentation forms (ﻻ, ﻷ…), remove tatweel (ـ), directional marks, BOM | pure noise |
| Collapse repeated ZWNJ, drop ZWNJ next to spaces | broken half-spaces |
| **Keep** the ZWNJ inside words («کتاب‌ها», «می‌روم») | it is correct Persian orthography; removing it creates wrong spellings the model then imitates |
| Strip junk (menus, fixed-width padding, boilerplate) | quality, not "normalization" |

| Do **not** | Why |
|---|---|
| Hazm-style stemming/lemmatisation, stop-word removal, tokenizing into words | destroys the text the model must learn to *write*; LLMs need full natural sentences |
| "Fix" spelling or convert colloquial to formal | removes the register variety users actually type |
| Remove diacritics (حرکات) globally or lowercase/strip accents like `mshojaei77` | deletes real letters (آ→ا, ئ→ی) |
| Normalize tool-call arguments, JSON, code or gold answers | exactness matters there; `normalize_fa` is applied to conversational text only |

**The important rule: train and inference must agree.** Users will type Arabic ي/ك and ASCII digits. Either (a) apply the same `normalize_fa` to user input before the model sees it (recommended, 1 line; it is published with the tokenizer), or (b) keep ~5-10% of training text un-normalized. We normalize training data and recommend (a); notebook 05's panel includes Arabic-letter variants if you want to test (b).

The extended tokenizer was *learned on normalized text*, so un-normalized input still works (byte-level fallback) but uses more tokens.
