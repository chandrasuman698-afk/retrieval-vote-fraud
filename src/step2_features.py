"""Rank the 30 credit card features by Random Forest importance on the pool."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier


PROJECT_DIR = Path(__file__).resolve().parents[1]
FEATURES = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount"]


def main(seed=0):
    split_dir = PROJECT_DIR / "results" / f"seed_{seed}"
    pool = pd.read_csv(split_dir / "pool.csv", dtype=float)

    # Parse the held-out splits as floats, then discard them.
    for filename in ("val.csv", "test.csv"):
        pd.read_csv(split_dir / filename, dtype=float)

    # Fit and rank using only the pool. Class is the target.
    forest = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    forest.fit(pool[FEATURES], pool["Class"])
    importances = pd.Series(forest.feature_importances_, index=FEATURES)
    top10 = importances.nlargest(10)

    (split_dir / "top10.txt").write_text("\n".join(top10.index) + "\n", encoding="utf-8")
    for feature, importance in top10.items():
        print(f"{feature:<6} {importance:.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args().seed)
