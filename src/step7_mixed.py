"""Summarize 20-neighbour majority votes across the five saved test splits."""

from pathlib import Path

import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parents[1] / "results"
BINS = [(0, 0, "0"), (1, 4, "1-4"), (5, 15, "5-15 (mixed)"),
        (16, 19, "16-19"), (20, 20, "20")]


def main():
    rows = []
    misses = []
    for seed in range(5):
        folder = RESULTS / f"seed_{seed}"
        labels = np.load(folder / "nbr_lab_test.npy")
        fraud = np.load(folder / "y_test.npy") == 1
        k = labels[:, :20].sum(axis=1)
        caught = fraud & (k >= 10)

        for low, high, name in BINS:
            in_bin = (low <= k) & (k <= high)
            rows.append({
                "seed": seed, "k_bin": name, "test_rows": in_bin.sum(),
                "real_frauds": (in_bin & fraud).sum(),
                "frauds_caught": (in_bin & caught).sum(),
            })

        # The zero-based row index identifies each miss within its seed's test set.
        for index in np.flatnonzero(fraud & ~caught):
            misses.append((seed, index, k[index]))

    per_seed = pd.DataFrame(rows)
    counts = ["test_rows", "real_frauds", "frauds_caught"]
    totals = per_seed.groupby("k_bin", sort=False, as_index=False)[counts].sum()
    totals.insert(0, "seed", "all")
    summary = pd.concat([per_seed, totals], ignore_index=True)
    missed = pd.DataFrame(misses, columns=["seed", "test_row_index", "k"])

    summary.to_csv(RESULTS / "mixed_summary.csv", index=False)
    missed.to_csv(RESULTS / "missed_frauds.csv", index=False)
    print(summary.to_string(index=False))
    print("\nMissed frauds (zero-based test row index)")
    print(missed.to_string(index=False))


if __name__ == "__main__":
    main()
