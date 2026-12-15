"""Evaluate all-feature tree baselines using pool training and validation thresholds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score
from xgboost import XGBClassifier

from step2_features import FEATURES
from step5_vote import best_threshold


PROJECT_DIR = Path(__file__).resolve().parents[1]


def main(seed=0):
    folder = PROJECT_DIR / "results" / f"seed_{seed}"
    pool = pd.read_csv(folder / "pool.csv", dtype=float)
    val = pd.read_csv(folder / "val.csv", dtype=float)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                 random_state=seed, n_jobs=-1),
    }
    thresholds = {}
    candidates = np.arange(1, 20) / 20
    for name, model in models.items():
        print(f"Fitting {name} on the pool (seed {seed})", flush=True)
        model.fit(pool[FEATURES], pool["Class"])
        val_probs = model.predict_proba(val[FEATURES])[:, 1].astype(float)
        thresholds[name] = best_threshold(val["Class"], val_probs, candidates)

    # Both thresholds are fixed before loading the test set.
    test = pd.read_csv(folder / "test.csv", dtype=float)
    truth = test["Class"]
    rows = []
    for name, model in models.items():
        test_probs = model.predict_proba(test[FEATURES])[:, 1].astype(float)
        predicted = test_probs >= thresholds[name]
        rows.append({
            "method": name, "threshold": thresholds[name],
            "precision": precision_score(truth, predicted, zero_division=0),
            "recall": recall_score(truth, predicted, zero_division=0),
            "F1": f1_score(truth, predicted, zero_division=0),
            "MCC": matthews_corrcoef(truth, predicted),
        })

    results = pd.DataFrame(rows)
    results.to_csv(folder / "baseline_results.csv", index=False)
    print(results.to_string(index=False, float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args().seed)
