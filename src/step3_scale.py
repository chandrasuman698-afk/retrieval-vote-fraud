"""Scale the selected features using statistics from the pool split."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]


def main(seed=0):
    split_dir = PROJECT_DIR / "results" / f"seed_{seed}"
    features = (split_dir / "top10.txt").read_text(encoding="utf-8").splitlines()
    if len(features) != 10 or len(set(features)) != 10 or "Class" in features:
        raise ValueError("top10.txt must list 10 distinct feature names excluding Class.")

    pool = pd.read_csv(split_dir / "pool.csv", dtype=float)
    # Preserve top10.txt order and fit the scaling statistics on the pool alone.
    pool_features = pool[features].to_numpy()
    mean = pool_features.mean(axis=0)
    std = pool_features.std(axis=0, ddof=0)
    if np.any(std == 0):
        raise ValueError("Cannot compute a z-score for a constant pool feature.")

    for name in ("pool", "val", "test"):
        frame = pool if name == "pool" else pd.read_csv(split_dir / f"{name}.csv", dtype=float)
        scaled = (frame[features].to_numpy() - mean) / std
        labels = frame["Class"].to_numpy(dtype=np.int64)
        np.save(split_dir / f"X_{name}.npy", scaled)
        np.save(split_dir / f"y_{name}.npy", labels)

        avg_mean = scaled.mean(axis=0).mean()
        avg_std = scaled.std(axis=0, ddof=0).mean()
        print(f"{name}: average column mean = {avg_mean:.8f}, average column std = {avg_std:.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args().seed)
