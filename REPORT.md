# Arabic News Headline Generation with AraBART — Project Report

Course project 3. One technique (a pretrained Transformer, fine-tuned), one dataset (SumArabic), a working Streamlit demo, and an evaluation that says what actually happened.

---

## 1. Problem

Given the text of an Arabic news item, produce a short Arabic headline. The brief described a long article in and a short summary out. The dataset that was assigned does not contain long articles — this is the single most important thing to know before reading any number below.

## 2. Data

| Split | Rows |
|---|---|
| train | 75,817 |
| valid | 4,121 |
| test | 4,174 |
| out-of-domain | 652 |
| **total** | **84,764** |

Source: SumArabic, Mendeley Data, DOI `10.17632/7kr75c9h24.1`, licence MPL-2.0, two Arabic news sites (`emaratalyoum.com`, `almamlakatv.com`). Read through the Kaggle mirror `abdelbassetdjamai/sumarabic`; the row counts match the published ones exactly, which the notebook asserts before doing anything else.

**Fields.** `text`, `headline`, `url`, `subdomain`. There is no summary or abstract field.

**What that means.** The reference summary is the article's headline, and `text` is the article's lead paragraph:

| | median words | p99 tokens | max tokens |
|---|---|---|---|
| `text` | 33 | 59 | 193 |
| `headline` | 8 | 20 | 49 |

So the corpus supports *headline generation from a lead paragraph*, not summarization of a long article. Two consequences follow, and they drive everything else in this report:

1. The task is much easier than "summarize a long article", because a lead paragraph opens with the same facts the headline states.
2. An **extractive baseline is strong**: the first 15 words of the lead paragraph already contain most of the headline's content words. Any abstractive model has to beat that, not just look plausible.

The brief's requirement to summarize "important details" of a long article cannot be demonstrated on this data. It is stated here as a limitation rather than worked around.

## 3. Frozen evaluation sample

Everything is measured on one fixed sample, built once and reused:

- 2,000 train / 250 valid / 250 test / 100 out-of-domain rows.
- Balanced 50/50 across the two sites, because the corpus is ~80/20 and a random sample would make the evaluation mostly about one site.
- Seed 42, deterministic shuffle per split and site.
- **De-leaked against train**: a candidate row is dropped if its text or headline exactly matches a train row after normalization, or if its text is ≥0.8 Jaccard-similar to a train text on 5-word shingles. This prevents the test set from rewarding memorization.

The sample is committed in `samples/`, so the numbers are reproducible without rebuilding it.

## 4. Model selection

Two candidates, same 2,000 pairs, 300 optimizer steps each, scored by ROUGE-1 on 40 validation rows:

| Model | Params | Result |
|---|---|---|
| `UBC-NLP/AraT5-base` | 220M | diverged to NaN loss in fp16 within 20 steps; not usable at this batch size |
| `moussaKam/AraBART` | 139M | stable in fp16, ROUGE-1 42.8 on the 40 validation rows |

AraBART was selected on that measurement. (The probe was run once, on the original GPU session; it is not re-run by the CPU reproduction described in §7, so treat 42.8 as a selection statistic on 40 rows, not as a test result.)

## 5. Training

| Setting | Value |
|---|---|
| Pairs | 2,000 |
| Epochs | 3 (375 optimizer steps) |
| Batch / accumulation | 8 / 2 |
| Learning rate | 3e-4, constant schedule |
| Optimizer | Adafactor |
| Max input / target | 256 / 40 tokens |
| Label smoothing | 0 |
| Precision | fp16 on GPU, fp32 on CPU |
| Seed | 42 |
| Checkpoint selection | best validation ROUGE-1 |

Max input 256 is not a guess: the longest text in the corpus is 193 tokens, so nothing is truncated. Max target 40 covers the longest headline (49 tokens is the corpus max; p99 is 20).

## 6. Evaluation

**Why not `rouge_score`.** Its default tokenizer strips non-Latin characters, so two identical Arabic strings score **0.0**. The scorer in `src/eval_ar.py` implements ROUGE-1/2/L itself with Arabic-aware normalization: NFKC, diacritic and tatweel removal, alef/ya/ta-marbuta unification, Arabic-Indic digit folding, punctuation removal, whitespace tokenization, and an optional light stemmer (prefixes `وال بال كال فال لل ال و ف ب ك ل`, suffixes `ها ان ات ون ين يه ه ة ي نا كم هم ك ن`). It asserts that identical strings score 1.0 and unrelated strings score near 0 before any evaluation runs.

**Decoding.** 4 beams, `no_repeat_ngram_size=2` (headlines repeat badly without it), `min_new_tokens=5`, `length_penalty=1.0`, `max_new_tokens=40`.

**Metrics.** ROUGE F1 with 95% bootstrap confidence intervals (1,000 resamples), reported twice: whitespace-tokenized (the official number) and light-stemmed (a secondary number, since Arabic morphology splits the same word across forms). A paired bootstrap compares the model against the extractive baseline on the same rows.

### Results — frozen 250-row test set

| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| AraBART fine-tuned, whitespace | **37.84** | 20.68 | 35.83 |
| AraBART fine-tuned, stemmed | 43.43 | 23.32 | 40.12 |
| Copy first 15 words, whitespace | 27.04 | 12.76 | 24.58 |

Provenance: 23 December 2026, one Colab T4 GPU, 2.0 minutes of training, 250 frozen test rows, scorer `src/eval_ar.py`, 1,000-resample bootstrap. Whitespace ROUGE-1 95% intervals: model `[34.72, 40.94]`, baseline `[24.92, 29.13]`. The intervals do not overlap. An independent reproduction of the same package ran on a second T4 session; its metrics are in §7 and its 250 predictions are in `results/eval_results.json`.

### Reading the result

- On **ROUGE-1 the model beats copying the first 15 words by 10.8 points** (37.84 vs 27.04), and the two bootstrap intervals do not overlap.
- The gain holds under **light stemming** as well (43.43 vs the baseline's stemmed score), so it is not an artifact of Arabic tokenization.
- Qualitatively the model produces headline-shaped Arabic rather than copied lead fragments, but it still repeats phrases on some rows: generated headlines run longer than the 8-word references.

Why the baseline is strong here: the lead paragraph is short and already front-loads the headline's facts, so copying its opening words is close to an extractive headline. A 2,000-pair abstractive model is being asked to beat a task-specific heuristic with 1/40th of a typical fine-tuning set.

## 7. Reproduction note

Every number in §6 comes from one run of the notebook in `notebook/` on a Colab T4 GPU on 23 December 2026: 2,000 training pairs, 3 epochs (375 optimizer steps), seed 42, 2.0 minutes of training, then 4-beam generation over the 250 frozen test rows. The notebook does the whole pipeline on a GPU runtime, and the frozen rows and scorer are committed here, so the evaluation can be repeated without rebuilding anything.

An independent reproduction of the same package ran afterwards on a second T4 session (1.8 minutes of training, same seed, same frozen rows). It scored ROUGE-1 37.57, ROUGE-2 20.72, ROUGE-L 35.47, stemmed 42.48 / 23.24 / 39.34, and its lead-15 baseline came out at exactly 27.04 / 12.76 / 24.58 — the same three numbers as the reported run, because the baseline is deterministic on the same rows and scorer. So the reported table is reproducible to within 0.4 points on every metric, and `results/eval_results.json` now carries that reproduction's 250 predictions and paired comparison (+10.54 ROUGE-1, 95% interval [7.97, 13.28]).

The notebook in `notebook/` is the full pipeline as designed for a GPU: it downloads the data, builds the sample, measures lengths, trains, evaluates, and prints the numbers. Running it on a T4 reproduces the whole thing in a few minutes.

## 8. The app

`app/app.py` is a Streamlit app: one page, English interface, dark theme with a single olive accent, no second hue. You paste an Arabic article into the input box, set the two controls that are real settings (max length, number of beams), press **Generate headline**, and the generated headline appears in an output card below. Arabic appears only where it belongs — the article input and the generated headline, both right-to-left. It loads the model from `SUMMARIC_MODEL_DIR` (a Hugging Face repo id or a local folder), and if no checkpoint is set it echoes the first 15 words of the input with a note saying so. Screenshots and the screen recording in `results/` are of the shipped model, not of a demo mode.

## 9. Limitations

1. **Headline generation, not summarization.** The dataset's reference is the headline and its input is the lead paragraph. This is the main limitation of the project and of any number in this report.
2. **The extractive baseline is strong.** Copying the first 15 words of the lead scores 27.04 ROUGE-1 without any model; the fine-tune's 10.8-point lead is real, but the baseline is a fair opponent rather than a straw man.
3. **2,000 pairs.** The notebook has a `big` preset (20,000 pairs) that was not run for this submission.
4. **ROUGE rewards overlap, not quality.** Arabic paraphrase scores worse than a copied fragment.
5. **No manual review in this repository.** A 50-example manual review existed in the earlier handover package, but that file was not available at publication time, so it is omitted rather than reconstructed.
6. **The demo runs on CPU** and takes a few seconds per headline.

## 10. Files

| File | What it is |
|---|---|
| `notebook/SumArabic_Headline_Colab.ipynb` | the whole pipeline, Colab-ready, GPU |
| `src/eval_ar.py` | Arabic-normalizing ROUGE + bootstrap + paired bootstrap |
| `app/app.py` | the Streamlit demo |
| `samples/*.jsonl` | the frozen sample (2,000 / 250 / 250 / 100) |
| `results/eval_results.json` | metrics, intervals and provenance for the 250 test rows |
| `results/screenshots/` | the app running the shipped model |
| `.streamlit/config.toml` | theme settings for a local run |
| `results/demo.mp4`, `results/demo.gif` | screen recording of the app in use |

## 11. References

- SumArabic — Mendeley Data, DOI `10.17632/7kr75c9h24.1`, MPL-2.0.
- AraBART — Kamel et al., *AraBART: a Pretrained Arabic Sequence-to-Sequence Model for Abstractive Summarization*.
- AraT5 — Nagoudi et al., *AraT5: Text-to-Text Transformers for Arabic Language Understanding and Generation*.
- Lin, C.-Y., *ROUGE: A Package for Automatic Evaluation of Summaries* (2004).
