# VERITAS 3D — Fake Product Review Forensic Desk

Multipage Flask application for scoring single product reviews and CSV batches for **Computer-Generated (CG)** vs. **Original (OR)** phrasing using out-of-fold NLP probabilities, LightGBM, and explainable linguistic signals.

## Performance (8,087-row test split, 40,432 total reviews)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (TF-IDF + LogReg) | 93.38% | 94.05% | 92.63% | 0.9333 | 0.9830 |
| **Advanced (LightGBM + OOF Text)** | **95.35%** | **95.42%** | **95.28%** | **0.9535** | **0.9906** |

## Scope Caveat
Scores reflect CG vs. OR training patterns from the Kaggle Fake Reviews Dataset—not a guarantee against human paid-spam or verified-purchase fraud.

## Run Locally
```bash
python -m app.app