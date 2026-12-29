import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline


NUMERIC_FEATURES = [
    "rating",
    "char_len",
    "word_count",
    "avg_word_len",
    "excl_count",
    "quest_count",
    "upper_ratio",
    "unique_word_ratio",
    "hype_count",
    "sentiment_compound",
    "rating_sentiment_gap",
    "is_duplicate_text",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multi-signal LightGBM fake review detector.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)

    y_train = train_df["label"].astype(int).values
    y_test = test_df["label"].astype(int).values

    if len(np.unique(y_train)) < 2:
        print("Warning: train split has only 1 class (tiny smoke-test dataset). Skipping fit.")
        return

    text_pipe = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )

    min_class_count = int(pd.Series(y_train).value_counts().min())
    if len(train_df) >= 10 and min_class_count >= 3:
        cv = StratifiedKFold(n_splits=min(5, min_class_count), shuffle=True, random_state=42)
        oof_text_prob = cross_val_predict(
            text_pipe,
            train_df["text"].fillna("").astype(str),
            y_train,
            cv=cv,
            method="predict_proba",
        )[:, 1]
    else:
        oof_text_prob = np.full(len(train_df), 0.5, dtype=float)

    text_pipe.fit(train_df["text"].fillna("").astype(str), y_train)
    test_text_prob = text_pipe.predict_proba(test_df["text"].fillna("").astype(str))[:, 1]

    X_train_num = train_df[NUMERIC_FEATURES].fillna(0.0).copy()
    X_test_num = test_df[NUMERIC_FEATURES].fillna(0.0).copy()
    X_train_num["oof_text_prob"] = oof_text_prob
    X_test_num["oof_text_prob"] = test_text_prob

    lgbm = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=15,
        random_state=42,
        verbose=-1,
    )
    lgbm.fit(X_train_num, y_train)

    preds = lgbm.predict(X_test_num)
    probs = lgbm.predict_proba(X_test_num)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probs)) if len(np.unique(y_test)) == 2 else None,
        "features_used": list(X_train_num.columns),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(text_pipe, args.out_dir / "text_prob_model.joblib")
    joblib.dump(lgbm, args.out_dir / "advanced_lgbm.joblib")
    (args.out_dir / "advanced_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("=== ADVANCED METRICS (Text OOF + Engineered Signals + LightGBM) ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print(f"Saved models to: {args.out_dir}")


if __name__ == "__main__":
    main()