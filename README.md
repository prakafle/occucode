# occucode: coding job titles to occupations with retrieval, open LLMs and an evaluation harness

HR and labor-market analytics often need to map a free-text job title ("Sr. Acct Mgr", "embedded engineer - remote")
to a standard occupation code. This project builds that mapper for the 1,016 occupations of the O*NET-SOC taxonomy
and spends most of its effort on evaluation: what each component adds, where it breaks, and whether its confidence
can be trusted.

Everything runs on open-weight models on a university GPU cluster (one A100 80GB per job), so no data leaves the
machine. All numbers below come from `results/summary.md`, which `scripts/08_summarize.py` writes from the saved
predictions.

## Data

- **Source.** O*NET 31.0 database: `job_titles.csv` (54,269 title rows) and the occupation descriptions and task
  statements. Titles are deduplicated after normalization into 44,679 unique titles. 6,377 of them are listed under
  more than one occupation, so the gold label is a set, and an answer counts as right if it is in the set.
- **Splits (`src/occucode/splits.py`).** Titles are split as unique strings, so the same title never appears in two
  splits. A random 15% of occupations (152) is held out completely: no training title belongs to any of them.
  - train 25,567, calibration 3,652, test 7,305 (seen occupations)
  - test_unseen 6,372 (titles of the 152 held-out occupations)
  - 1,783 titles that mix seen and held-out occupations are dropped
- **Hard titles.** Evaluation titles whose closest training title has a fuzzy match score below 80 of 100 (36% of
  test). This checks that results are not driven by near-copies of training titles.
- **Edge cases (`src/occucode/edge.py`).** 2,000 test titles rewritten by fixed, seeded rules, 500 of each kind:
  abbreviations ("Senior Account Manager" to "Sr. Acct Mgr"), one-letter typos, job-posting noise ("- Remote",
  "II", "- Hiring Immediately") and one-word titles ("Machine Operator" to "Operator").

## Systems

1. **TF-IDF + linear classifier.** Word and character n-grams, logistic loss. Can only predict occupations seen in
   training.
2. **Dense retrieval.** `BAAI/bge-base-en-v1.5` from Hugging Face, off the shelf and fine-tuned with
   sentence-transformers (pairs of training title and occupation description, in-batch negatives, duplicate texts
   kept out of a batch, 2 epochs, 99 seconds on one A100). Two scores per occupation: similarity to its description
   (`doc`), and the larger of that and the best similarity to a training title listed under it (`combined`).
3. **LLM rerank with structured output.** Qwen3-8B or Qwen3-1.7B (thinking off) served with vLLM reads the top 10
   retrieved occupations and returns JSON constrained to a schema: a one-sentence reason, a code from the candidate
   list or NONE, and a confidence. Decoding is constrained to the schema. Every returned code was a candidate or NONE,
   and 2 of 15,000 Qwen3-8B outputs (113 of 15,000 for Qwen3-1.7B) failed to parse and count as wrong.
4. **Few-shot rerank (`rerank-ex`).** Same, but each candidate also shows the three training titles under it that
   are most similar to the query, retrieved with the fine-tuned embedder. This variant was added after the plain
   rerank lost to retrieval (see below).
5. **Tool-calling agent.** The LLM gets the first search results and three tools, `search_occupations(query)`,
   `get_occupation(code)` (description and main tasks) and `submit_answer(code, confidence)`, for up to 5 steps.
   All titles advance one step per batched vLLM call.

LLM systems are run on fixed random samples (1,500 calibration, 2,000 each of test, test_unseen and edge titles).
Retrieval top-1 on the same rows is the paired reference.

## Results

Accuracy is exact O*NET code match, with 95% bootstrap intervals.

### Retrieval and baselines (full sets)

| System | Test | Test, hard titles | Unseen occupations | Edge cases | Recall@10, test |
|---|---|---|---|---|---|
| TF-IDF + linear classifier | 55.4 [54.3, 56.6] | 52.4 | 0.0 | 38.3 | 88.6 |
| bge-base, description only | 31.3 [30.3, 32.4] | 29.5 | 26.9 | 21.6 | 62.1 |
| fine-tuned, description only | 48.5 [47.4, 49.7] | 46.8 | 39.5 | 31.1 | 80.7 |
| fine-tuned, combined | 54.3 [53.2, 55.5] | 52.7 | 9.8 | 35.3 | 90.7 |

- Fine-tuning lifts description-only retrieval from 31.3% to 48.5% on test, and from 26.9% to 39.5% on occupations
  it never saw in training, so it learned how titles relate to descriptions, not just the training labels.
- Matching against training titles (`combined`) gives the best test accuracy and 90.7% recall at 10, but drops
  unseen occupations to 9.8%: seen occupations with a similar training title crowd them out. Recall at 10 on
  test_unseen is only 38.6%, which caps every LLM step built on these candidates.

### LLM steps (paired with retrieval top-1 on the same rows)

| System | Test | Change vs retrieval | Unseen | Change | Edge | Change | Tokens per title | Seconds per 1k titles |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B rerank | 47.9 | -6.5 [-8.9, -4.0] | 31.3 | +21.3 [+19.5, +23.2] | 35.9 | +0.7 [-1.6, +2.9] | 632 | 52 |
| Qwen3-8B few-shot rerank | 56.8 | +2.4 [+0.5, +4.2] | 25.8 | +15.8 [+14.1, +17.5] | 40.9 | +5.7 [+3.8, +7.6] | 834 | 68 |
| Qwen3-8B agent | 52.4 | -1.9 [-4.3, +0.3] | 22.9 | +12.9 [+11.5, +14.4] | 37.0 | +1.7 [-0.2, +3.7] | 716 | 24 |
| Qwen3-1.7B rerank | 39.5 | -14.9 [-17.4, -12.5] | 23.1 | +13.1 [+11.5, +14.9] | 28.4 | -6.9 [-8.9, -4.6] | 657 | 27 |
| Qwen3-1.7B few-shot rerank | 42.9 | -11.6 [-14.1, -8.9] | 18.6 | +8.6 [+7.2, +10.2] | 31.2 | -4.1 [-6.2, -2.1] | 853 | 30 |
| Qwen3-1.7B agent | 42.4 | -12.0 [-14.1, -10.0] | 17.8 | +7.8 [+6.5, +9.0] | 29.7 | -5.6 [-7.5, -3.7] | 3,227 | 58 |

Seconds are for greedy decoding on one A100 80GB (the 8B agent is fast because it stops after one step).

- **Plain reranking hurt on familiar occupations.** Given only occupation descriptions, Qwen3-8B picked plausible
  codes that O*NET does not list for the title and lost 6.5 points to retrieval on test. It gained 21.3 points on
  unseen occupations, where retrieval's top pick is usually a wrong seen occupation.
- **Showing labeled examples fixed it.** With three known titles per candidate, Qwen3-8B beat retrieval on test
  (+2.4 points), on edge cases (+5.7, with typos going from 32.0% to 43.4%) and on unseen occupations (+15.8).  On unseen occupations the plain rerank is still better, since the
  examples come only from seen occupations and pull answers toward them. The lead over the best non-LLM system is
  small: on the same 2,000 test titles the TF-IDF classifier scores 55.2%, 1.5 points below.
- **The agent did not use its tools well.** Qwen3-8B submitted an answer at the first step for every title (0
  searches, 0 lookups). Qwen3-1.7B searched 1.2 times per title, used about 3,200 tokens per title against about 650
  for one rerank call, finished 92 to 95% of titles and lost 12 points on test. More autonomy was not better here.
- **Model size matters.** The 1.7B model loses to plain retrieval on test and edge cases in every setup.

### Edge cases by kind (accuracy, %)

| System | Abbreviation | Typo | Posting noise | One-word title |
|---|---|---|---|---|
| TF-IDF + linear classifier | 40.0 | 40.0 | 52.8 | 20.4 |
| fine-tuned retrieval, combined | 43.6 | 32.0 | 51.4 | 14.2 |
| Qwen3-8B few-shot rerank | 49.0 | 43.4 | 54.4 | 17.0 |

One-word titles ("Operator", "Driver") are ambiguous for every system, which is the case for sending a title to a
person.

### Can the confidence be trusted?

Each LLM answer has three confidence signals: the confidence the model writes in its JSON (verbal), the share of
five extra samples at temperature 0.7 that agree (vote), and the gap between the top two retrieval scores (margin).

- **None supports exact-code abstention.** Even the 20% of test titles a system is most sure about are wrong 21 to
  51% of the time. With a Clopper-Pearson bound and fixed-sequence testing on the calibration split, no threshold
  for any system reaches 5%, 10% or 20% error at the exact-code level. The model's own verbal confidence is
  overconfident (expected calibration error 0.37 to 0.45).
- **At the SOC major-group level it works in distribution and breaks under shift.** For the 8B few-shot rerank
  with vote confidence and a 20% error target, the calibrated threshold accepts 93.8% of test titles with 18.9%
  error, within target. The same threshold accepts 89.0% of unseen-occupation titles with 36.9% error and 87.0% of
  edge cases with 28.2% error. The guarantee only holds for data like the calibration set.

### Are the labels or the models wrong? (LLM as judge)

`microsoft/phi-4`, a different model family, judged 1,000 answers from the Qwen3-8B plain rerank.

- Agreement with the gold labels was 55.0% (Cohen's kappa 0.18). The judge accepted 82.7% of answers, the gold
  labels 42.5%.
- When the gold labels said wrong, the judge still accepted 74.1%. Reading a sample of these shows both effects.
  Some gold labels are catch-all occupations ("Torsion Spring Coiling Machine Setter" is filed under "Metal Workers
  and Plastic Workers, All Other", while the model chose "Coil Winders, Tapers, and Finishers"). Some judge verdicts
  are too lenient ("Creosoting Engineer" accepted as "Materials Engineers").
- Catch-all gold labels make up about 16% of test titles but 19 to 29% of each system's errors.

So exact-match accuracy understates quality, and an LLM judge overstates it. The judge is not a substitute for
labels. The 450 disagreements are in `results/judge_disagreements.csv` for review by hand.

## Limitations

- One split seed. LLM results are on samples of 1,500 to 2,000 titles, with paired bootstrap intervals.
- The few-shot variant was designed after seeing the plain rerank results on the calibration and test splits, so
  its test gain is less clean than a pre-registered comparison.
- Edge cases are synthetic rewrites. Real job postings are messier.
- The judge was not checked against human labels.
- Gold labels come from O*NET's title lists, which are incomplete for titles that fit several occupations.

## Reproduce

```
pip install -e .            # vLLM needs a CUDA GPU
make data baselines         # CPU
make embedder retrieve rerank agent judge summary   # GPU
make test
```

`configs/experiments.yaml` sets every model and setting. Change a model there and rerun to refresh
`results/summary.md`. Cluster job scripts are in `hpcc/`.

## Layout

```
src/occucode/   onet.py (data), splits.py, edge.py, retrieval.py, llm.py (prompts, schemas, tools), metrics.py
scripts/        01_prepare ... 08_summarize, one step each
results/        summary.md, summary.json, judge.json, judge_disagreements.csv, preds/ (one file per system and split)
```

## Data license

This project includes information from the O*NET 31.0 Database by the U.S. Department of Labor, Employment and
Training Administration (USDOL/ETA), used under the CC BY 4.0 license. O*NET is a trademark of USDOL/ETA. The data
was modified here (titles normalized, deduplicated and split, and edge cases generated). USDOL/ETA has not
approved, endorsed or tested these modifications.
