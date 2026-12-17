import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
)

from graphrag_mlops.dataset import load_processed


def main():
    frame = pd.read_csv(
        "reports/results/vector_validation.csv"
    )

    frame = frame[frame["k"] == 5].copy()

    questions = load_processed("validation")

    labels = {
        q["query_id"]: q["question_type"] == "null_query"
        for q in questions
    }

    frame["expected_null"] = (
        frame["query_id"].map(labels)
    )

    scores = frame["top_score"].to_numpy(
        dtype=float
    )

    expected = frame["expected_null"].to_numpy(
        dtype=bool
    )

    assert np.isfinite(scores).all()

    thresholds = np.linspace(
        scores.min() - 0.001,
        scores.max() + 0.001,
        301,
    )

    rows = []

    for threshold in thresholds:
        predicted = scores < threshold

        tn, fp, fn, tp = confusion_matrix(
            expected,
            predicted,
            labels=[False, True],
        ).ravel()

        rows.append({
            "threshold": float(threshold),
            "precision": precision_score(
                expected, predicted,
                zero_division=0,
            ),
            "recall": recall_score(
                expected, predicted,
                zero_division=0,
            ),
            "f1": f1_score(
                expected, predicted,
                zero_division=0,
            ),
            "accuracy": accuracy_score(
                expected, predicted,
            ),
            "false_rejection_rate": (
                fp / max(fp + tn, 1)
            ),
            "rejected_pct": (
                100 * predicted.mean()
            ),
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
        })

    results = pd.DataFrame(rows)

    best_f1 = results.sort_values(
        "f1", ascending=False
    ).iloc[0]

    safe = results[
        results["false_rejection_rate"] <= 0.05
    ]

    best_safe = safe.sort_values(
        ["recall", "precision"],
        ascending=False,
    ).iloc[0]

    auc = roc_auc_score(expected, -scores)

    print("\nSCORE DISTRIBUTION")
    print(
        frame.groupby("expected_null")["top_score"]
        .describe()
        .round(4)
        .to_string()
    )

    print("\nROC-AUC:", round(auc, 4))

    print("\nBEST F1 CONFIGURATION")
    print(best_f1.round(4).to_string())

    print("\nCONSERVATIVE CONFIGURATION")
    print(best_safe.round(4).to_string())

    config = {
        "best_f1_threshold": float(
            best_f1["threshold"]
        ),
        "conservative_threshold": float(
            best_safe["threshold"]
        ),
        "selected_threshold": float(
            best_safe["threshold"]
        ),
        "roc_auc": float(auc),
        "compression_budget": 128,
    }

    Path("configs").mkdir(exist_ok=True)

    with open("configs/null_detection.json", "w") as f:
        json.dump(config, f, indent=2)

    results.to_csv(
        "reports/results/null_tuning.csv",
        index=False,
    )

    print("\nSAVED CONFIGURATION")
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
