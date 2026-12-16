
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ORIGINAL = ROOT / "results"
REPRODUCED = ROOT / "verification"

DATASETS = ["CICIDS2017", "UNSW-NB15"]
METHODS = ["baseline", "chi_square", "rfe", "rf_importance"]

records = []


def record(dataset, item, passed):
    records.append({
        "Dataset": dataset,
        "Verification Item": item,
        "Status": "Passed" if passed else "Failed"
    })


# 1. Compare training samples and selected features
for dataset in DATASETS:
    original = ORIGINAL / "feature_selection" / dataset
    reproduced = REPRODUCED / "feature_selection" / dataset

    files = ["training_indices.npy"] + [
        f"{method}_indices.npy" for method in METHODS
    ]

    for filename in files:
        a = np.load(original / filename)
        b = np.load(reproduced / filename)

        record(dataset, filename, np.array_equal(a, b))


# 2. Compare experimental results
keys = ["dataset", "algorithm", "feature_method"]

a = pd.read_csv(
    ORIGINAL / "model_evaluation" / "all_experimental_results.csv"
)

b = pd.read_csv(
    REPRODUCED / "model_evaluation" / "all_experimental_results.csv"
)

a = a.sort_values(keys).reset_index(drop=True)
b = b.sort_values(keys).reset_index(drop=True)

same_configs = (
    len(a) == len(b) == 40
    and not a.duplicated(keys).any()
    and not b.duplicated(keys).any()
    and a[keys].equals(b[keys])
)

record("Both", "40 experimental configurations", same_configs)

if same_configs:
    exact_columns = [
        "n_features", "training_samples", "testing_samples",
        "tn", "fp", "fn", "tp"
    ]

    metric_columns = [
        "accuracy", "precision", "recall", "f1_score", "fpr"
    ]

    for dataset in DATASETS:
        x = a[a["dataset"] == dataset]
        y = b[b["dataset"] == dataset]

        for col in exact_columns:
            record(
                dataset, col,
                np.array_equal(x[col], y[col])
            )

        for col in metric_columns:
            record(
                dataset, col,
                np.allclose(
                    x[col], y[col],
                    rtol=1e-9, atol=1e-12
                )
            )

    # 3. Record computational timing differences
    for col in ["training_time_s", "detection_time_ms"]:
        records.append({
            "Dataset": "Both",
            "Verification Item": col,
            "Status": "Recorded - variation expected",
            "Original Mean": a[col].mean(),
            "Reproduced Mean": b[col].mean()
        })


# 4. Export comparison summary
summary = pd.DataFrame(records)

output = ORIGINAL / "reproduction_comparison.csv"

summary.to_csv(output, index=False)

print(summary.to_string(index=False))
print("\nPassed:", (summary["Status"] == "Passed").sum())
print("Failed:", (summary["Status"] == "Failed").sum())
print(f"\nSummary saved to: {output}")