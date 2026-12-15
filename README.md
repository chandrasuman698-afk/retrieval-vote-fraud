# How much of LLM fraud detection comes from the retrieved neighbours?

A label-only control for retrieval-augmented LLM fraud detection, on the credit card fraud dataset (CCF).

## Idea

Recent work [1] detects fraud in tabular data by retrieving the 20 most similar past transactions, writing them as text **together with their true labels**, and asking an LLM for a 1–5 risk score. On CCF this lifts LLMs from about 0 F1 (direct prompting) to as high as 0.79.

Because the labels of the neighbours are in the prompt, part of that gain may come from the labels alone rather than from the LLM reasoning over the features. This repo measures that part. It keeps the same retrieval and replaces the LLM with a simple vote over the neighbours' labels.

## Setup

The retrieval side follows the reference setup [1]:

| Step | Here |
|---|---|
| Data | CCF, 284,807 transactions, 0.17% fraud |
| Split | stratified: 8,000 test, 2,000 validation, rest is the retrieval pool |
| Features | top 10 by random-forest importance, fitted on the pool |
| Scaling | z-score with pool mean and std |
| Retrieval | cosine similarity, nearest neighbours from the pool only |
| Neighbours | n = 20 (also 5, 10, 40) |

The decision step is where this differs:

| | Reference [1] | Here |
|---|---|---|
| Decision | LLM reads the neighbours and outputs a risk score, ≥ 4 = fraud | vote over neighbour labels, no LLM |
| Rules | — | **majority** (≥ n/2 fraud, no tuning); **count** (≥ T fraud, T tuned on validation MCC); **weighted** (similarity-weighted fraud share, cut-off tuned on validation MCC) |
| Splits | one split | 5 random splits (seeds 0–4), mean ± std |
| Tree baselines | tuned RF / XGBoost / TabM, reported on the reference split | untuned RF and XGBoost on the same 5 splits, threshold tuned on validation |
| Leakage checks | features and scaling fitted on the pool | same, and also: thresholds chosen on validation and applied once to test; results also reported without test rows that have an exact copy in the pool |
| Hardware | GPUs | laptop CPU |

## Results

### Neighbour vote vs reference LLMs (test F1, CCF)

| Method | F1 | MCC |
|---|---|---|
| **Vote, majority, n = 20** | **0.819 ± 0.057** | 0.826 ± 0.057 |
| Vote, majority, n = 20, exact copies removed | 0.805 ± 0.054 | 0.813 ± 0.056 |
| Vote, tuned count, n = 20 | 0.788 ± 0.043 | 0.793 ± 0.045 |
| Vote, weighted, n = 20 | 0.806 ± 0.058 | 0.811 ± 0.058 |
| Random forest (same splits, untuned) | 0.812 ± 0.073 | 0.818 ± 0.076 |
| XGBoost (same splits, untuned) | 0.811 ± 0.043 | 0.816 ± 0.046 |
| *Reference [1]: Gemma 3-12B + retrieval* | *0.79* | *0.80* |
| *Reference [1]: Gemma 3-27B + retrieval* | *0.79* | *0.78* |
| *Reference [1]: GPT-OSS-120B + retrieval* | *0.44* | *0.46* |
| *Reference [1]: Qwen3-14B + retrieval* | *0.31* | *0.36* |
| *Reference [1]: GPT-OSS-20B + retrieval* | *0.24* | *0.32* |

Mean ± std over 5 splits. Reference numbers are copied from [1] and come from a different split, so they are indicative only.

### Effect of the number of neighbours (F1)

| n | count | weighted | majority |
|---|---|---|---|
| 5 | 0.822 ± 0.041 | 0.801 ± 0.058 | 0.831 ± 0.040 |
| 10 | 0.806 ± 0.079 | 0.806 ± 0.079 | 0.805 ± 0.055 |
| 20 | 0.788 ± 0.043 | 0.806 ± 0.058 | 0.819 ± 0.057 |
| 40 | 0.766 ± 0.059 | 0.774 ± 0.056 | 0.825 ± 0.073 |

### How often do the neighbours disagree? (n = 20, all 5 splits, 40,000 test rows, 70 frauds)

| Fraud neighbours out of 20 | Test rows | Frauds | Caught by majority vote |
|---|---|---|---|
| 0 | 39,781 | 11 | 0 |
| 1–4 | 156 | 5 | 0 |
| **5–15 (mixed)** | **22** | 16 | 14 |
| 16–19 | 24 | 22 | 22 |
| 20 | 17 | 16 | 16 |

## Findings

1. **A label-only vote matches the best retrieval-augmented LLM on CCF.** The majority vote reaches 0.82 F1 (0.81 without exact copies), against 0.79 for the best LLM in [1] and 0.08–0.44 for the other LLMs.
2. **Mixed neighbourhoods are very rare.** Only 22 of 40,000 test rows (0.05%) have 5–15 fraud neighbours. For almost every transaction the labels of the neighbours already decide the answer, which leaves little room for reasoning over features.
3. **Most missed frauds are invisible to retrieval.** 11 of the 18 frauds missed by the vote have no fraud neighbour at all. An LLM given the same 20 neighbours is unlikely to catch them.
4. **Upper bound for LLM reasoning on CCF.** Frauds missed with 1–15 fraud neighbours are 7 of 70 (10%). This is the most that better reasoning over the same neighbours could add.
5. **A few fraud neighbours is already a strong signal.** 16 of the 22 mixed rows are fraud, against a base rate of 0.17%.
6. **Tuning on validation is unstable.** Each validation set has only 3 frauds, and the untuned majority rule does at least as well as the tuned rules.
7. **Duplicates do not drive the result.** CCF contains exact duplicate transactions (seed 0: 51 test rows have an identical row in the pool, 1 of them fraud). Removing them lowers F1 by about 0.015–0.02 for every rule.
8. **Cosine ignores magnitude.** In seed 0, 1,298 test rows have a top-1 cosine similarity above 0.9999, because scaled versions of a vector score as identical.

## Limitations

- Only CCF. Feature-rich datasets such as IEEE-CIS may have more mixed neighbourhoods, where LLMs that reason over features could add more [1].
- Each test split has only 14 frauds, so one extra catch moves F1 by about 0.05. Differences under about 0.05 should be read as "comparable".
- The random forest and XGBoost here are not tuned. Tuned versions in [1] reach 0.85 and 0.89 F1.
- The code for [1] is not public, so the splits differ from the reference split.
- No LLM is run here. The comparison with LLMs uses the numbers reported in [1].
- The vote gives no written explanation. Readable rationales remain an advantage of the LLM approach [1].

## How to run

```bash
pip install -r requirements.txt
# download creditcard.csv from Kaggle ("Credit Card Fraud Detection", mlg-ulb) into data/
python src/run_all.py              # steps 1-6 for seeds 0-4, writes results/summary.csv
python src/step7_mixed.py          # neighbourhood table, missed frauds
python src/step8_no_duplicates.py  # results without exact copies
```

| Script | What it does |
|---|---|
| `step1_split.py` | stratified split into pool / validation / test |
| `step2_features.py` | top 10 features by random-forest importance on the pool |
| `step3_scale.py` | z-score with pool statistics |
| `step4_neighbours.py` | 40 nearest pool rows by cosine similarity, exact-copy count |
| `step5_vote.py` | vote rules, thresholds from validation, test metrics |
| `step6_baselines.py` | random forest and XGBoost on the same splits |
| `step7_mixed.py` | how many test rows have mixed neighbourhoods |
| `step8_no_duplicates.py` | metrics without test rows that have an exact copy in the pool |
| `run_all.py` | runs steps 1–6 for all seeds and writes the summary |

Outputs in `results/`: `summary.csv`, `mixed_summary.csv`, `no_duplicates.csv`, `missed_frauds.csv`.

## Reference

[1] X. Tan, Y. Ma, X. Zhang. *Understanding Structured Financial Data with LLMs: A Case Study on Fraud Detection.* ACL 2026. [arXiv:2512.13040](https://arxiv.org/abs/2512.13040)
