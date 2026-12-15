"""Run the six steps for five splits and summarize their test metrics."""

import subprocess
import sys
from pathlib import Path

import pandas as pd


SRC = Path(__file__).resolve().parent
RESULTS = SRC.parent / "results"
SEEDS = range(5)
STEPS = (
    "step1_split.py", "step2_features.py", "step3_scale.py",
    "step4_neighbours.py", "step5_vote.py", "step6_baselines.py",
)


def summarize():
    frames = []
    for seed in SEEDS:
        folder = RESULTS / f"seed_{seed}"
        votes = pd.read_csv(folder / "vote_results.csv").rename(columns={"rule": "method"})
        baselines = pd.read_csv(folder / "baseline_results.csv")
        frames.extend([votes, baselines])
    combined = pd.concat(frames, ignore_index=True)
    combined["n"] = combined["n"].astype("Int64")

    # Keep the baselines' empty n group. pandas std uses sample SD (ddof=1).
    summary = combined.groupby(["method", "n"], dropna=False, sort=False).agg(
        F1_mean=("F1", "mean"), F1_std=("F1", "std"),
        MCC_mean=("MCC", "mean"), MCC_std=("MCC", "std"),
    ).reset_index()
    summary.to_csv(RESULTS / "summary.csv", index=False)

    display = summary[["method", "n"]].copy()
    for metric in ("F1", "MCC"):
        display[metric] = [
            f"{mean:.4f} ± {std:.4f}"
            for mean, std in zip(summary[f"{metric}_mean"], summary[f"{metric}_std"])
        ]
    print(display.to_string(index=False))


def main():
    for seed in SEEDS:
        for script in STEPS:
            print(f"Seed {seed} | {script}", flush=True)
            subprocess.run([sys.executable, str(SRC / script), "--seed", str(seed)], check=True)
    summarize()


if __name__ == "__main__":
    main()
