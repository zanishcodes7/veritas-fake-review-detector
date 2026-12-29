import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


HYPE_WORDS = {
    "amazing", "awesome", "best", "buy now", "excellent", "fantastic",
    "flawless", "greatest", "must have", "perfect", "phenomenal", "unbelievable",
}

TEXT_CANDIDATES = ["text_", "review_text", "review", "text", "content", "body"]
LABEL_CANDIDATES = ["label", "class", "target", "is_fake", "sentiment"]
RATING_CANDIDATES = ["rating", "stars", "score"]
CATEGORY_CANDIDATES = ["category", "product_category", "domain"]


def find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {col.lower(): col for col in df.columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def normalize_label(val) -> int:
    s = str(val).strip().lower()
    if s in {"cg", "fake", "fraud", "1", "true", "yes", "deceptive"}:
        return 1
    if s in {"or", "genuine", "real", "0", "false", "no", "truthful"}:
        return 0
    raise ValueError(f"Unrecognized label value: {val!r}")


def count_hype_phrases(text_lower: str) -> int:
    return sum(1 for phrase in HYPE_WORDS if phrase in text_lower)


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    text_col = find_column(df, TEXT_CANDIDATES)
    label_col = find_column(df, LABEL_CANDIDATES)
    rating_col = find_column(df, RATING_CANDIDATES)
    category_col = find_column(df, CATEGORY_CANDIDATES)

    if not text_col or not label_col:
        raise ValueError("Dataset must contain recognizable text and label columns.")

    out = pd.DataFrame()
    out["text"] = df[text_col].fillna("").astype(str)
    out["label"] = df[label_col].apply(normalize_label).astype(int)
    out["category"] = df[category_col].fillna("unknown").astype(str) if category_col else "unknown"

    if rating_col:
        out["rating"] = pd.to_numeric(df[rating_col], errors="coerce").fillna(3.0)
    else:
        out["rating"] = 3.0

    # Text & linguistic features
    text_lower = out["text"].str.lower()
    tokens = out["text"].apply(lambda t: re.findall(r"\b\w+\b", t.lower()))

    out["char_len"] = out["text"].str.len()
    out["word_count"] = tokens.apply(len)
    out["avg_word_len"] = np.where(
        out["word_count"] > 0,
        out["char_len"] / np.maximum(out["word_count"], 1),
        0.0,
    )
    out["excl_count"] = out["text"].str.count("!")
    out["quest_count"] = out["text"].str.count(r"\?")
    out["upper_ratio"] = out["text"].apply(
        lambda t: sum(1 for c in t if c.isupper()) / max(len(t), 1)
    )
    out["unique_word_ratio"] = tokens.apply(
        lambda toks: len(set(toks)) / max(len(toks), 1)
    )
    out["hype_count"] = text_lower.apply(count_hype_phrases)

    # Sentiment & rating mismatch
    analyzer = SentimentIntensityAnalyzer()
    sentiments = out["text"].apply(lambda t: analyzer.polarity_scores(t)["compound"])
    out["sentiment_compound"] = sentiments
    norm_rating = ((out["rating"] - 1.0) / 4.0) * 2.0 - 1.0  # maps 1..5 -> -1..+1
    out["rating_sentiment_gap"] = (norm_rating - out["sentiment_compound"]).abs()

    # Duplicate / template signals
    out["is_duplicate_text"] = out["text"].duplicated(keep=False).astype(int)

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build engineered features for fake review detection.")
    parser.add_argument("--input", type=Path, default=Path("data/reviews.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    raw_df = pd.read_csv(args.input)
    feat_df = extract_features(raw_df)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(args.out_dir / "features.csv", index=False)

    # Guard against tiny smoke-test datasets where stratify would fail
    class_counts = feat_df["label"].value_counts()
    can_stratify = (
        len(feat_df) >= 10
        and len(class_counts) == 2
        and class_counts.min() >= 2
    )
    stratify_target = feat_df["label"] if can_stratify else None

    if len(feat_df) >= 4:
        train_df, test_df = train_test_split(
            feat_df,
            test_size=max(args.test_size, 0.25) if len(feat_df) < 10 else args.test_size,
            random_state=42,
            stratify=stratify_target,
        )
    else:
        train_df, test_df = feat_df.copy(), feat_df.copy()

    train_df.to_csv(args.out_dir / "train.csv", index=False)
    test_df.to_csv(args.out_dir / "test.csv", index=False)

    print(f"Extracted {feat_df.shape[1]} columns across {len(feat_df)} rows.")
    print(f"Saved: {args.out_dir / 'features.csv'}, train.csv ({len(train_df)}), test.csv ({len(test_df)})")


if __name__ == "__main__":
    main()