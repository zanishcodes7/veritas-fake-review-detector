import argparse
import json
import re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


HYPE_WORDS = {
    "amazing", "awesome", "best", "buy now", "excellent", "fantastic",
    "flawless", "greatest", "must have", "perfect", "phenomenal", "unbelievable",
}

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

_ANALYZER = SentimentIntensityAnalyzer()


def build_single_feature_row(
    text: str,
    rating: float = 3.0,
    is_duplicate_text: int = 0,
) -> pd.DataFrame:
    text_str = str(text or "")
    text_lower = text_str.lower()
    tokens = re.findall(r"\b\w+\b", text_lower)
    char_len = len(text_str)
    word_count = len(tokens)

    sentiment = float(_ANALYZER.polarity_scores(text_str)["compound"])
    rating_val = float(rating if rating is not None else 3.0)
    norm_rating = ((rating_val - 1.0) / 4.0) * 2.0 - 1.0

    row = {
        "rating": rating_val,
        "char_len": float(char_len),
        "word_count": float(word_count),
        "avg_word_len": float(char_len / max(word_count, 1)) if word_count > 0 else 0.0,
        "excl_count": float(text_str.count("!")),
        "quest_count": float(len(re.findall(r"\?", text_str))),
        "upper_ratio": float(sum(1 for c in text_str if c.isupper()) / max(char_len, 1)),
        "unique_word_ratio": float(len(set(tokens)) / max(word_count, 1)),
        "hype_count": float(sum(1 for p in HYPE_WORDS if p in text_lower)),
        "sentiment_compound": sentiment,
        "rating_sentiment_gap": float(abs(norm_rating - sentiment)),
        "is_duplicate_text": float(is_duplicate_text),
    }
    return pd.DataFrame([row], columns=NUMERIC_FEATURES)


def explain_signals(row: pd.Series, text_prob: float) -> list[str]:
    signals: list[str] = []
    if row["rating_sentiment_gap"] >= 0.85:
        signals.append("Strong mismatch between star rating and review sentiment")
    if row["hype_count"] >= 2:
        signals.append(f"High promotional hype phrasing ({int(row['hype_count'])} matches)")
    if row["excl_count"] >= 2:
        signals.append(f"Excessive exclamation marks ({int(row['excl_count'])})")
    if row["upper_ratio"] >= 0.25:
        signals.append("Elevated ALL-CAPS usage")
    if row["word_count"] < 8:
        signals.append("Very short / low-detail review text")
    if row["is_duplicate_text"] >= 1:
        signals.append("Duplicate or template-like review text detected in batch")
    if text_prob >= 0.70:
        signals.append("Text n-gram pattern resembles synthetic/deceptive phrasing")
    if not signals:
        signals.append("No major linguistic or rating-mismatch anomalies detected")
    return signals


class FakeReviewPredictor:
    def __init__(self, models_dir: Path = Path("models")) -> None:
        self.text_model = joblib.load(models_dir / "text_prob_model.joblib")
        self.lgbm_model = joblib.load(models_dir / "advanced_lgbm.joblib")

    def predict_one(
        self,
        text: str,
        rating: float = 3.0,
        is_duplicate_text: int = 0,
    ) -> dict:
        feat_df = build_single_feature_row(text, rating=rating, is_duplicate_text=is_duplicate_text)
        text_prob = float(self.text_model.predict_proba(pd.Series([str(text or "")]))[0, 1])

        X_model = feat_df.copy()
        X_model["oof_text_prob"] = text_prob

        fake_prob = float(self.lgbm_model.predict_proba(X_model)[0, 1])
        label = "Fake" if fake_prob >= 0.5 else "Genuine"

        if fake_prob >= 0.75:
            risk_level = "High"
        elif fake_prob >= 0.45:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        return {
            "label": label,
            "fake_probability": round(fake_prob * 100, 2),
            "text_model_probability": round(text_prob * 100, 2),
            "risk_level": risk_level,
            "signals": explain_signals(feat_df.iloc[0], text_prob),
        }

    def predict_batch(self, df: pd.DataFrame) -> list[dict]:
        text_col = next(
            (c for c in ["text_", "review_text", "review", "text", "content", "body"] if c in df.columns),
            None,
        )
        if not text_col:
            raise ValueError("CSV must contain a review text column (e.g. text, review_text, text_).")

        rating_col = next((c for c in ["rating", "stars", "score"] if c in df.columns), None)
        texts = df[text_col].fillna("").astype(str)
        dup_flags = texts.duplicated(keep=False).astype(int)

        results = []
        for idx, text in enumerate(texts):
            rating = float(pd.to_numeric(df[rating_col].iloc[idx], errors="coerce")) if rating_col else 3.0
            if np.isnan(rating):
                rating = 3.0
            res = self.predict_one(text=text, rating=rating, is_duplicate_text=int(dup_flags.iloc[idx]))
            res["row"] = idx + 1
            res["text_preview"] = text[:120]
            results.append(res)
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-review fake detection CLI.")
    parser.add_argument("--text", required=True, help="Review text to score")
    parser.add_argument("--rating", type=float, default=5.0, help="Star rating (1-5)")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    predictor = FakeReviewPredictor(args.models_dir)
    result = predictor.predict_one(text=args.text, rating=args.rating)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()