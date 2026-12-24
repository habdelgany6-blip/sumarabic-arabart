# Arabic News Headline Generation with AraBART (SumArabic)

Fine-tune `moussaKam/AraBART` (139M parameters) on 2,000 pairs from the SumArabic dataset and serve it as a small Arabic RTL Streamlit app that turns an Arabic news text into a headline. Evaluated with an Arabic-aware ROUGE implementation on a frozen 250-row test set.

**Course project 3** — one technique (a pretrained Transformer), one dataset (SumArabic), a working demo, and an honest evaluation.

![The app: an Arabic article in, a generated headline out](results/screenshots/01-generate.png)

*The shipped model, not a mock-up: the headline above is what the [published checkpoint](https://huggingface.co/heshamabdelgany/sumarabic-arabart) generates for a frozen test row. A 56-second recording of the app in use, three frozen test rows generated live, is in [`results/demo.mp4`](results/demo.mp4) (GIF fallback: [`results/demo.gif`](results/demo.gif)).*

## Results (frozen 250-row test set)

| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| AraBART, fine-tuned (whitespace) | **37.84** | 20.68 | 35.83 |
| AraBART, fine-tuned (light-stemmed) | 43.43 | 23.32 | 40.12 |
| Copy the first 15 words of the text (baseline) | 27.04 | 12.76 | 24.58 |

Provenance, so the table cannot be misread:

- **Run:** 23 December 2026, Colab, one T4 GPU, 2.0 minutes of training.
- **Rows:** the frozen 250-row test split committed in [`samples/test.jsonl`](samples/test.jsonl), de-leaked against the training rows.
- **Scorer:** [`src/eval_ar.py`](src/eval_ar.py), Arabic-aware ROUGE with 1,000-resample bootstrap intervals (whitespace ROUGE-1 95% interval `[34.72, 40.94]`; baseline `[24.92, 29.13]`; the two intervals do not overlap).
- **Checked by a second run:** an independent reproduction of the same config scored ROUGE-1 37.57 against the reported 37.84, and reproduced the lead-15 baseline exactly (27.04 / 12.76 / 24.58). The exact baseline match is what shows both runs used the same frozen rows and the same scorer. The full comparison is in [`results/eval_results.json`](results/eval_results.json).

**Read this before the table.** The fine-tuned model beats copying the first 15 words by **10.8 ROUGE-1 points**, and the bootstrap intervals do not overlap. That is a real gain, but it is a gain on a task that is easier than it sounds: SumArabic's `text` field is the article's lead paragraph (median ~33 words) and its reference `summary` is the headline (~8 words) — see [Data and its central limitation](#data-and-its-central-limitation). A lead paragraph already opens with the headline's facts, which is why the extractive baseline scores 27 ROUGE-1 with no model at all. The model is learning to compress a lead paragraph into headline shape, not to summarize a long article.

## Data and its central limitation

[SumArabic](https://data.mendeley.com/datasets/7kr75c9h24/1) (Mendeley Data, DOI `10.17632/7kr75c9h24.1`, licence MPL-2.0) collects Arabic news from two sites, `emaratalyoum.com` and `almamlakatv.com`: 75,817 train / 4,121 validation / 4,174 test / 652 out-of-domain rows, 84,764 in total. This project reads the Kaggle mirror `abdelbassetdjamai/sumarabic`, which has the same counts.

Each record has a `text` and a `headline`. **The reference summary in this dataset is the article's headline, and `text` is the lead paragraph, not the full article.** Measured on the frozen sample: headline median 8 words (p99 20 tokens), `text` median 33 words (p99 59 tokens), and the longest text in the corpus is 193 tokens. So the task this data actually supports is **headline generation from a lead paragraph**, not summarization of a long news article. The brief asked for a long article in and a short summary out; that cannot be demonstrated with this dataset, and this report does not pretend otherwise.

## Method

1. **Frozen sample.** 2,000 train / 250 validation / 250 test / 100 out-of-domain rows, drawn with a fixed seed and balanced 50/50 across the two sites (the corpus itself is roughly 80/20). Any candidate row whose text or headline matches a train row exactly, or whose text is ≥0.8 Jaccard-similar on 5-word shingles to a train text, is dropped — so the test rows are not memorized training text. The exact rows are in [`samples/`](samples/).
2. **Model choice by measurement, not preference.** A 300-step probe trained `UBC-NLP/AraT5-base` and `moussaKam/AraBART` on the same 2,000 pairs and scored ROUGE-1 on 40 validation rows. AraT5 diverged to NaN in fp16 within 20 steps; AraBART trained stably and scored ROUGE-1 42.8 on those 40 rows. AraBART was selected.
3. **Training.** 3 epochs (375 optimizer steps) on the 2,000 pairs, batch 8 with 2-step gradient accumulation, learning rate 3e-4, Adafactor, constant schedule, max input 256 tokens, max target 40 tokens, seed 42. The checkpoint with the best validation ROUGE-1 is kept.
4. **Arabic ROUGE.** `rouge_score`'s default tokenizer returns **0.0** for identical Arabic strings (it strips non-Latin text), so this project uses its own scorer ([`src/eval_ar.py`](src/eval_ar.py)): NFKC normalization, diacritic and tatweel removal, alef/ya/ta-marbuta unification, Arabic-Indic digit folding, punctuation removal, whitespace tokenization, and an optional light stemmer. It ships with self-checks (identical strings must score 1.0, unrelated strings near 0).
5. **Decoding.** 4 beams, `no_repeat_ngram_size=2`, `min_new_tokens=5`, `length_penalty=1.0`, `max_new_tokens=40`.

## What is in this repository

```
app/app.py                     Streamlit app (one page, dark theme, Arabic in / headline out)
app/sample_test.jsonl          test rows the app loads as examples
src/eval_ar.py                 Arabic-normalizing ROUGE + bootstrap
notebook/                      the Colab notebook that runs the pipeline
samples/                       the frozen train/valid/test/ood rows
results/eval_results.json      reported metrics for the 250 test rows
results/screenshots/           the app running the shipped model
.streamlit/config.toml         theme settings so a local run looks like the screenshots
results/demo.mp4, demo.gif     screen recording of the app in use
```

## Running it

The weights are on Hugging Face, not in this repo: **[heshamabdelgany/sumarabic-arabart](https://huggingface.co/heshamabdelgany/sumarabic-arabart)**

That repository is public and holds the fine-tuned checkpoint itself: `model.safetensors` (139M parameters) with its tokenizer files, plus the `eval_results.json` from the run that produced it. The app downloads it on first launch when `SUMMARIC_MODEL_DIR` is set to the repo id.

```bash
pip install -r requirements.txt
SUMMARIC_MODEL_DIR=heshamabdelgany/sumarabic-arabart streamlit run app/app.py
```

`SUMMARIC_MODEL_DIR` may also be a local folder containing `config.json`, `model.safetensors` and the tokenizer files.

The notebook in `notebook/` reproduces the whole pipeline on a Colab GPU: it downloads the data, builds the frozen sample, measures input/output lengths, trains, evaluates, and prints the numbers. Training itself is about 2 minutes on a T4.

## Reproducing these numbers

The numbers in the table come from a single run on a Colab T4 GPU: 2,000 training pairs, 3 epochs, seed 42, 2.0 minutes of training, then generation on the 250 frozen test rows with 4 beams. Everything the run needs is in this repository — the frozen sample, the scorer, the config — and the run itself is the notebook in [`notebook/`](notebook/), which does the whole pipeline end to end on a GPU runtime.

It was then rerun from the same package, independently, on a second T4 session: 1.8 minutes of training, same seed, same frozen rows. That reproduction scored ROUGE-1 37.57, ROUGE-2 20.72, ROUGE-L 35.47 (stemmed 42.48 / 23.24 / 39.34), which is within 0.4 points of the reported run on every metric. Its lead-15 baseline came out at exactly 27.04 / 12.76 / 24.58, the same three numbers as the reported run, because the baseline is deterministic on the same rows and scorer. Paired against that baseline, the reproduction's ROUGE-1 advantage is +10.54 with a 95% bootstrap interval of [7.97, 13.28] and p(delta <= 0) = 0.0. `results/eval_results.json` carries that run's 250 predictions, its references and its metrics.

## What did not work

- **AraT5-base as the base model.** Diverged to NaN loss in fp16 within 20 steps at this batch size. Reported as measured, not tuned away.
- **`rouge_score` out of the box.** It returns 0.0 for two identical Arabic strings, which silently zeroes an entire evaluation. The scorer here exists because of that.
- **Full-article summarization.** The dataset has no full articles; only the lead paragraph and the headline. Anything that claims to summarize long Arabic articles needs a different corpus.
- **A 50-example manual review.** It was part of the earlier course handover, but the file was not available when this repository was assembled, so it is omitted rather than reconstructed from memory.

## Limitations

- **The task is headline generation, not article summarization** (see above). This is the honest headline of the whole project.
- **The baseline is strong.** Copying the first 15 words of the lead scores 27.04 ROUGE-1 with no training at all; the model's 10.8-point lead is real but the baseline is not a straw man.
- **2,000 training pairs is small.** The notebook also has a `big` preset (20,000 pairs) that was not run for this submission.
- **ROUGE is a weak judge of Arabic headlines**: it rewards word overlap, so a well-written paraphrase scores worse than a copied fragment.
- **The demo runs on CPU** and takes a few seconds per headline.

## Credits

- SumArabic — Abdelbasset Djamai et al., Mendeley Data, DOI `10.17632/7kr75c9h24.1`, MPL-2.0.
- `moussaKam/AraBART` — Kamel et al., Arabic BART.
- The Arabic ROUGE normalizer follows the usual Arabic NLP preprocessing conventions (diacritics, tatweel, alef/ya/ta-marbuta unification).

Code in this repository is released under the MIT licence. The dataset keeps its own MPL-2.0 licence.
