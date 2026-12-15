"""Split the credit card dataset into a pool, validation set, and test set."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_DIR = Path(__file__).resolve().parents[1]


def main(seed=0):
    # Keep the original CSV values, including the precision of numeric features.
    data = pd.read_csv(PROJECT_DIR / "data" / "creditcard.csv", dtype=str)

    # Stratify both draws by the fraud label. Only remaining rows enter the pool.
    remaining, test = train_test_split(
        data, test_size=8000, stratify=data["Class"], random_state=seed
    )
    pool, val = train_test_split(
        remaining, test_size=2000, stratify=remaining["Class"], random_state=seed
    )

    output_dir = PROJECT_DIR / "results" / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, split in [("pool", pool), ("val", val), ("test", test)]:
        split.to_csv(output_dir / f"{name}.csv", index=False)
        frauds = split["Class"].eq("1").sum()
        print(f"{name}: {len(split):,} rows, {frauds:,} frauds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args().seed)
