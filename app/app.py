from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
APP_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = APP_DIR / "templates"
STATIC_DIR = APP_DIR / "static"

ALLOWED_IMAGE_MIMES = {"image/png", "image/jpeg", "image/webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024

app = Flask(
    __name__,
    template_folder=str(TEMPLATES_DIR),
    static_folder=str(STATIC_DIR),
)

HYPE_TERMS = (
    "best ever",
    "buy now",
    "10/10",
    "miracle",
    "life changing",
    "must buy",
    "game changer",
    "highly recommend",
    "five stars",
)


def _load_artifacts() -> dict[str, Any]:
    artifacts: dict[str, Any] = {
        "text_model": None,
        "lgbm_model": None,
        "metrics": {},
    }
    for name in ("text_prob_model.joblib", "baseline_tfidf_lr.joblib"):
        p = MODELS_DIR / name
        if p.exists():
            artifacts["text_model"] = joblib.load(p)
            break

    for name in ("advanced_lgbm.joblib", "lgbm_model.joblib"):
        p = MODELS_DIR / name
        if p.exists():
            artifacts["lgbm_model"] = joblib.load(p)
            break

    metrics_path = MODELS_DIR / "advanced_metrics.json"
    if metrics_path.exists():
        try:
            artifacts["metrics"] = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            artifacts["metrics"] = {}
    return artifacts


ARTIFACTS = _load_artifacts()


def _heuristic_signals(text: str, rating: float, fake_prob: float, text_prob: float) -> list[str]:
    signals: list[str] = []
    lower = text.lower()
    words = text.split()
    excl = text.count("!")
    hype_hits = sum(1 for term in HYPE_TERMS if term in lower)
    caps = sum(1 for ch in text if ch.isupper())
    caps_ratio = caps / max(len(text), 1)

    if len(words) < 6:
        signals.append("Very short / low-detail review text")
    if excl >= 3:
        signals.append(f"Excessive exclamation marks ({excl})")
    if hype_hits > 0:
        signals.append(f"High promotional hype phrasing ({hype_hits} matches)")
    if caps_ratio > 0.18 and len(text) > 12:
        signals.append(f"Elevated uppercase ratio ({caps_ratio * 100:.1f}%)")
    if text_prob >= 65.0:
        signals.append("Text n-gram pattern resembles synthetic/deceptive phrasing")
    if rating >= 4.5 and fake_prob >= 70.0:
        signals.append("High star rating paired with template-like phrasing")
    if not signals:
        signals.append("No major linguistic or rating-mismatch anomalies detected")
    return signals


def _score_reviews(texts: list[str], ratings: list[float]) -> list[dict[str, Any]]:
    seen_texts: dict[str, int] = {}
    for t in texts:
        key = " ".join(t.lower().split())
        seen_texts[key] = seen_texts.get(key, 0) + 1

    text_model = ARTIFACTS.get("text_model")
    lgbm_model = ARTIFACTS.get("lgbm_model")

    text_probs = np.full(len(texts), 0.5, dtype=float)
    if text_model is not None and hasattr(text_model, "predict_proba"):
        try:
            probs = text_model.predict_proba(texts)
            text_probs = probs[:, 1] if probs.ndim == 2 and probs.shape[1] > 1 else probs.ravel()
        except Exception:
            text_probs = np.full(len(texts), 0.5, dtype=float)

    results: list[dict[str, Any]] = []
    for idx, (text, rating) in enumerate(zip(texts, ratings)):
        t_prob = float(np.clip(text_probs[idx], 0.0, 1.0))
        norm_key = " ".join(text.lower().split())
        is_dup = 1.0 if seen_texts.get(norm_key, 0) > 1 else 0.0

        words = text.split()
        char_len = float(len(text))
        word_count = float(len(words))
        avg_word_len = char_len / max(word_count, 1.0)
        excl_count = float(text.count("!"))
        quest_count = float(text.count("?"))
        upper_ratio = float(sum(1 for c in text if c.isupper()) / max(char_len, 1.0))
        unique_ratio = float(len({w.lower() for w in words}) / max(word_count, 1.0))
        hype_count = float(sum(1 for term in HYPE_TERMS if term in text.lower()))
        sentiment_compound = 0.7 if rating >= 4 else (-0.7 if rating <= 2 else 0.0)
        rating_sentiment_gap = abs((rating / 5.0) - ((sentiment_compound + 1.0) / 2.0))

        fake_prob = t_prob
        if lgbm_model is not None:
            feature_names = ARTIFACTS.get("metrics", {}).get("features_used")
            feature_map = {
                "rating": float(rating),
                "char_len": char_len,
                "word_count": word_count,
                "avg_word_len": avg_word_len,
                "excl_count": excl_count,
                "quest_count": quest_count,
                "upper_ratio": upper_ratio,
                "unique_word_ratio": unique_ratio,
                "hype_count": hype_count,
                "sentiment_compound": sentiment_compound,
                "rating_sentiment_gap": rating_sentiment_gap,
                "is_duplicate_text": is_dup,
                "oof_text_prob": t_prob,
            }
            try:
                if feature_names:
                    row_df = pd.DataFrame(
                        [[feature_map.get(k, 0.0) for k in feature_names]],
                        columns=feature_names,
                    )
                    pred = lgbm_model.predict_proba(row_df)
                else:
                    row_arr = np.array([list(feature_map.values())], dtype=float)
                    pred = lgbm_model.predict_proba(row_arr)
                fake_prob = float(np.clip(pred[0, 1] if pred.ndim == 2 else pred[0], 0.0, 1.0))
            except Exception:
                fake_prob = t_prob

        fake_pct = round(fake_prob * 100.0, 2)
        text_pct = round(t_prob * 100.0, 2)
        label = "Fake" if fake_prob >= 0.5 else "Genuine"
        risk_level = "High" if fake_pct >= 75 else ("Medium" if fake_pct >= 45 else "Low")
        signals = _heuristic_signals(text, rating, fake_pct, text_pct)
        if is_dup:
            signals.append("Duplicate review text detected inside batch")

        preview = text if len(text) <= 140 else f"{text[:137]}..."
        results.append(
            {
                "row": idx + 1,
                "rating": rating,
                "label": label,
                "fake_probability": fake_pct,
                "text_model_probability": text_pct,
                "risk_level": risk_level,
                "signals": signals,
                "text_preview": preview,
            }
        )
    return results


def _extract_reviews_with_gemini_vision(image_bytes: bytes, mime_type: str) -> list[str]:
    """
    Extract individual review texts from a screenshot using Gemini Vision.
    Reads GEMINI_API_KEY from the environment (never hard-coded).
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-3.5-flash-lite:generateContent?key={api_key}"
    )

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "Extract every distinct customer product review from this screenshot. "
                            "Ignore UI chrome, headers, and navigation buttons. "
                            "Return ONLY a JSON array of strings, e.g. [\"review 1\", \"review 2\"]."
                        )
                    },
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": base64.b64encode(image_bytes).decode("ascii"),
                        }
                    },
                ],
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.1,
        },
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Gemini API error ({exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error calling Gemini API: {exc.reason}") from exc

    candidates = body.get("candidates") or []
    parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
    raw_text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()

    if not raw_text:
        return []

    parsed = json.loads(raw_text)
    if isinstance(parsed, list):
        return [str(item).strip() for item in parsed if str(item).strip()]
    if isinstance(parsed, dict) and isinstance(parsed.get("reviews"), list):
        return [str(item).strip() for item in parsed["reviews"] if str(item).strip()]
    return []


@app.get("/style.css")
def root_style():
    return send_from_directory(app.static_folder, "style.css")


@app.get("/script.js")
def root_script():
    return send_from_directory(app.static_folder, "script.js")


@app.route("/")
@app.route("/index.html")
def home_page():
    return render_template("index.html", active_page="intro")


@app.route("/problem.html")
def problem_page():
    return render_template("problem.html", active_page="problem")


@app.route("/solution.html")
def solution_page():
    return render_template("solution.html", active_page="solution")


@app.route("/how-it-works.html")
def how_it_works_page():
    return render_template("how-it-works.html", active_page="how")


@app.route("/detector.html")
def detector_page():
    return render_template("detector.html", active_page="detector")


@app.post("/api/predict")
@app.post("/predict")
def predict_single():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if not text:
        return jsonify({"error": "Review text is required."}), 400

    try:
        rating = float(payload.get("rating", 3))
    except (TypeError, ValueError):
        rating = 3.0
    rating = float(np.clip(rating, 1.0, 5.0))

    scored = _score_reviews([text], [rating])[0]
    return jsonify(scored)


@app.post("/api/analyse-screenshot")
def analyse_screenshot():
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return jsonify({"error": "Please upload a screenshot under field 'image'."}), 400

    mime_type = (upload.mimetype or "").lower()
    if mime_type not in ALLOWED_IMAGE_MIMES:
        return jsonify({"error": "Unsupported image type. Use PNG, JPG, or WEBP."}), 400

    image_bytes = upload.read()
    if len(image_bytes) > MAX_IMAGE_BYTES:
        return jsonify({"error": "Screenshot exceeds the 10 MB limit."}), 413

    try:
        extracted_texts = _extract_reviews_with_gemini_vision(image_bytes, mime_type)
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503
    except NotImplementedError as exc:
        return jsonify({"error": str(exc)}), 501

    ratings = [3.0] * len(extracted_texts)
    scored = _score_reviews(extracted_texts, ratings) if extracted_texts else []

    reviews_out: list[dict[str, Any]] = []
    for text, item in zip(extracted_texts, scored):
        conf = (
            float(item["fake_probability"] if item["label"] == "Fake" else (100.0 - item["fake_probability"]))
            / 100.0
        )
        label = "Likely Fake" if item["label"] == "Fake" else "Likely Genuine"
        reason = item["signals"][0] if item.get("signals") else "Scored by text classifiers."
        reviews_out.append(
            {
                "text": text,
                "label": label,
                "confidence": round(conf, 4),
                "reason": reason,
            }
        )

    total = len(reviews_out)
    fake_count = sum(1 for r in reviews_out if r["label"] == "Likely Fake")
    fake_percent = round((fake_count / total) * 100) if total else 0
    avg_confidence = round(sum(r["confidence"] for r in reviews_out) / total, 4) if total else 0.0

    if fake_percent >= 50:
        trust = "Low"
    elif fake_percent >= 20:
        trust = "Medium"
    else:
        trust = "High"

    return jsonify(
        {
            "reviews": reviews_out,
            "overall": {
                "trust": trust,
                "fake_percent": fake_percent,
                "avg_confidence": avg_confidence,
            },
        }
    )


@app.post("/predict-batch")
def predict_batch():
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return jsonify({"error": "Please upload a CSV file."}), 400

    try:
        raw_bytes = upload.read()
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        return jsonify({"error": f"Could not parse CSV: {exc}"}), 400

    text_col = next((c for c in ("text", "review_text", "text_") if c in df.columns), None)
    if text_col is None:
        return jsonify({"error": "CSV must contain a text, review_text, or text_ column."}), 400

    rating_col = "rating" if "rating" in df.columns else None
    texts = df[text_col].fillna("").astype(str).tolist()
    if rating_col:
        ratings = pd.to_numeric(df[rating_col], errors="coerce").fillna(3.0).clip(1.0, 5.0).tolist()
    else:
        ratings = [3.0] * len(texts)

    results = _score_reviews(texts, ratings)
    total = len(results)
    fake_count = sum(1 for r in results if r["label"] == "Fake")
    genuine_count = total - fake_count
    avg_fake = round(sum(r["fake_probability"] for r in results) / max(total, 1), 2)

    return jsonify(
        {
            "total": total,
            "fake_count": fake_count,
            "genuine_count": genuine_count,
            "average_fake_probability": avg_fake,
            "results": results,
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)