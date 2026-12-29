import argparse
import json
from pathlib import Path
import pandas as pd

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


def audit_dataset(csv_path: Path, report_path: Path) -> None:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    text_col = find_column(df, TEXT_CANDIDATES)
    label_col = find_column(df, LABEL_CANDIDATES)
    rating_col = find_column(df, RATING_CANDIDATES)
    category_col = find_column(df, CATEGORY_CANDIDATES)

    missing_counts = df.isna().sum().to_dict()
    exact_duplicates = int(df.duplicated().sum())
    text_duplicates = int(df.duplicated(subset=[text_col]).sum()) if text_col else 0

    label_dist = df[label_col].value_counts(dropna=False).to_dict() if label_col else {}
    rating_dist = (
        df[rating_col].value_counts(dropna=False).sort_index().to_dict()
        if rating_col
        else {}
    )
    category_count = int(df[category_col].nunique()) if category_col else 0

    report = {
        "file": str(csv_path),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "detected_mapping": {
            "text": text_col,
            "label": label_col,
            "rating": rating_col,
            "category": category_col,
        },
        "missing_values": missing_counts,
        "exact_duplicate_rows": exact_duplicates,
        "duplicate_texts": text_duplicates,
        "label_distribution": label_dist,
        "rating_distribution": rating_dist,
        "unique_categories": category_count,
    }

    print("=== DATASET AUDIT SUMMARY ===")
    print(f"Rows: {report['rows']} | Columns: {len(df.columns)}")
    print(f"Mapped columns -> text: {text_col}, label: {label_col}, rating: {rating_col}, category: {category_col}")
    print(f"Exact duplicate rows: {exact_duplicates} | Duplicate texts: {text_duplicates}")
    print(f"Missing values: {missing_counts}")
    if label_dist:
        print(f"Label distribution: {label_dist}")
    if rating_dist:
        print(f"Rating distribution: {rating_dist}")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved audit report to: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit fake product review dataset.")
    parser.add_argument("--input", type=Path, default=Path("data/reviews.csv"))
    parser.add_argument("--report", type=Path, default=Path("models/audit_report.json"))
    args = parser.parse_args()
    audit_dataset(args.input, args.report)