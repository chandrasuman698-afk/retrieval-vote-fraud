"""Retrieve the 40 nearest pool rows and check raw-feature overlap with test."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
K = 40
BATCH_SIZE = 256
RAW_FEATURES = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount"]


def load_unit_rows(path):
    rows = np.load(path).astype(np.float32, order="C")
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    # A zero vector stays zero and receives a similarity of zero.
    np.divide(rows, norms, out=rows, where=norms != 0)
    return rows


def retrieve(split_dir, name, pool, pool_labels):
    queries = load_unit_rows(split_dir / f"X_{name}.npy")
    indices = np.empty((len(queries), K), dtype=np.intp)
    similarities = np.empty((len(queries), K), dtype=np.float32)

    for start in range(0, len(queries), BATCH_SIZE):
        scores = queries[start:start + BATCH_SIZE] @ pool.T
        # Select one row at a time to avoid a batch-sized partition buffer.
        for row, values in enumerate(scores, start=start):
            cutoff = np.partition(values, len(pool) - K)[-K]
            above = np.flatnonzero(values > cutoff)
            tied = np.flatnonzero(values == cutoff)[:K - len(above)]
            candidates = np.concatenate((above, tied))
            # Resolve equal scores by ascending zero-based pool row index.
            order = np.lexsort((candidates, -values[candidates]))
            best = candidates[order]
            indices[row] = best
            similarities[row] = values[best]
        del values, scores

    np.save(split_dir / f"nbr_idx_{name}.npy", indices)
    np.save(split_dir / f"nbr_sim_{name}.npy", similarities)
    np.save(split_dir / f"nbr_lab_{name}.npy", pool_labels[indices])
    return similarities


def report_duplicates(split_dir):
    # Deduplicate the pool keys so each matching test row counts exactly once.
    pool_keys = pd.read_csv(split_dir / "pool.csv", usecols=RAW_FEATURES,
                            float_precision="round_trip").drop_duplicates()
    test = pd.read_csv(split_dir / "test.csv", float_precision="round_trip")
    matches = test.merge(pool_keys, on=RAW_FEATURES, how="inner", validate="many_to_one")
    print(f"Test rows with an exact 30-feature pool match: {len(matches):,}")
    print(f"Fraudulent test rows among those matches: {matches['Class'].eq(1).sum():,}")


def main(seed=0):
    split_dir = PROJECT_DIR / "results" / f"seed_{seed}"
    pool = load_unit_rows(split_dir / "X_pool.npy")
    pool_labels = np.load(split_dir / "y_pool.npy")
    if len(pool) < K or pool_labels.shape != (len(pool),):
        raise ValueError("Expected at least 40 pool rows and one label per row.")

    retrieve(split_dir, "val", pool, pool_labels)
    test_sim = retrieve(split_dir, "test", pool, pool_labels)
    print(f"Test rows with top-1 cosine similarity > 0.9999: {(test_sim[:, 0] > 0.9999).sum():,}")
    report_duplicates(split_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args().seed)
