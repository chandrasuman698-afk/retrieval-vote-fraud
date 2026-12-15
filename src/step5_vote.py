"""Choose neighbour-vote thresholds on validation, then evaluate on test."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score


PROJECT_DIR = Path(__file__).resolve().parents[1]
NEIGHBOUR_COUNTS = (5, 10, 20, 40)


def load_split(folder, split):
    labels = np.load(folder / f"nbr_lab_{split}.npy")
    similarities = np.load(folder / f"nbr_sim_{split}.npy")
    truth = np.load(folder / f"y_{split}.npy")
    return labels, similarities, truth


def vote_scores(labels, similarities, n):
    fraud = labels[:, :n]
    weights = similarities[:, :n].astype(np.float64)
    totals = weights.sum(axis=1)
    # If all the weights sum to zero, assign a weighted score of zero.
    weighted = np.divide(
        (weights * fraud).sum(axis=1), totals,
        out=np.zeros_like(totals), where=totals != 0,
    )
    return fraud.sum(axis=1), weighted


def best_threshold(truth, scores, candidates):
    # Candidates are ascending. max keeps the first threshold tied for best MCC.
    return max(candidates, key=lambda t: matthews_corrcoef(truth, scores >= t))


def main(seed=0):
    folder = PROJECT_DIR / "results" / f"seed_{seed}"
    labels, similarities, truth = load_split(folder, "val")
    thresholds = {}
    for n in NEIGHBOUR_COUNTS:
        count, weighted = vote_scores(labels, similarities, n)
        thresholds[n] = {
            "count": best_threshold(truth, count, range(1, n + 1)),
            "weighted": best_threshold(truth, weighted, np.arange(1, 21) / 20),
            "majority": (n + 1) // 2,  # Integer equivalent of count >= n/2.
        }

    labels, similarities, truth = load_split(folder, "test")
    rows = []
    for n in NEIGHBOUR_COUNTS:
        count, weighted = vote_scores(labels, similarities, n)
        for rule, threshold in thresholds[n].items():
            scores = weighted if rule == "weighted" else count
            predicted = scores >= threshold
            rows.append({
                "n": n, "rule": rule, "threshold": threshold,
                "precision": precision_score(truth, predicted, zero_division=0),
                "recall": recall_score(truth, predicted, zero_division=0),
                "F1": f1_score(truth, predicted, zero_division=0),
                "MCC": matthews_corrcoef(truth, predicted),
            })

    results = pd.DataFrame(rows)
    results.to_csv(folder / "vote_results.csv", index=False)
    print(results.to_string(index=False, float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args().seed)
