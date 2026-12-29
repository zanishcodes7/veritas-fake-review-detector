import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TF-IDF + Logistic Regression baseline.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--out-model", type=Path, default=Path("models/baseline_tfidf_lr.joblib"))
    parser.add_argument("--out-metrics", type=Path, default=Path("models/baseline_metrics.json"))
    args = parser.parse_args()

    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)

    X_train = train_df["text"].fillna("").astype(str)
    y_train = train_df["label"].astype(int)
    X_test = test_df["text"].fillna("").astype(str)
    y_test = test_df["label"].astype(int)

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=5000,
                sublinear_tf=True,
            ),
        ),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])

    if y_train.nunique() < 2:
        print("Warning: train split has only 1 class (tiny smoke-test dataset). Skipping fit.")
        return

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probs)) if y_test.nunique() == 2 else None,
    }

    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.out_model)
    args.out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("=== BASELINE METRICS (TF-IDF + LogReg) ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print(f"Saved model to: {args.out_model}")


if __name__ == "__main__":
    main()