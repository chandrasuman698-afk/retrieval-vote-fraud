"""Evaluate the saved neighbour votes with and without exact pool matches."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef

from step2_features import FEATURES
from step5_vote import NEIGHBOUR_COUNTS, PROJECT_DIR, load_split, vote_scores


def duplicate_mask(folder, truth):
    pool = pd.read_csv(folder / "pool.csv", usecols=FEATURES, float_precision="round_trip")
    test = pd.read_csv(folder / "test.csv", float_precision="round_trip")
    np.testing.assert_array_equal(test["Class"].to_numpy(), truth)

    # A left join preserves test order. Unique pool keys give one flag per test row.
    matches = test[FEATURES].merge(
        pool.drop_duplicates(), on=FEATURES, how="left", sort=False,
        indicator=True, validate="many_to_one",
    )
    return matches["_merge"].eq("both").to_numpy()


def main():
    results = PROJECT_DIR / "results"
    rows = []
    for seed in range(5):
        folder = results / f"seed_{seed}"
        labels, similarities, truth = load_split(folder, "test")
        duplicate = duplicate_mask(folder, truth)
        keep = ~duplicate
        print(f"Seed {seed}: {duplicate.sum()} duplicate test rows, "
              f"{truth[duplicate].sum()} fraudulent", flush=True)

        saved = pd.read_csv(folder / "vote_results.csv").set_index(["n", "rule"])
        for n in NEIGHBOUR_COUNTS:
            count, weighted = vote_scores(labels, similarities, n)
            for rule in ("count", "weighted", "majority"):
                original = saved.loc[(n, rule)]
                score = weighted if rule == "weighted" else count
                predicted = score >= original["threshold"]
                f1_all = f1_score(truth, predicted, zero_division=0)
                mcc_all = matthews_corrcoef(truth, predicted)
                np.testing.assert_allclose(
                    [f1_all, mcc_all], original[["F1", "MCC"]], rtol=0, atol=1e-12
                )
                rows.append({
                    "seed": seed, "n": n, "rule": rule,
                    "F1_all": f1_all, "MCC_all": mcc_all,
                    "F1_nodup": f1_score(truth[keep], predicted[keep], zero_division=0),
                    "MCC_nodup": matthews_corrcoef(truth[keep], predicted[keep]),
                })

    table = pd.DataFrame(rows)
    table.to_csv(results / "no_duplicates.csv", index=False)
    # Each seed contributes one value. pandas std uses the sample SD.
    summary = table.groupby(["n", "rule"], sort=False)[
        ["F1_all", "MCC_all", "F1_nodup", "MCC_nodup"]
    ].agg(lambda values: f"{values.mean():.4f} ± {values.std():.4f}")
    print(summary.to_string())


if __name__ == "__main__":
    main()
