"""Inquiry category classifier: TF-IDF + Logistic Regression with confidence handling."""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import clean_text

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "inquiry_classifier.pkl"
VECTORIZER_PATH = ROOT / "models" / "tfidf_vectorizer.pkl"

CATEGORIES = [
    "AI/ML", "Web Development", "Mobile Development",
    "Cloud/DevOps", "Automation", "Data Analytics",
]

# Confidence policy (documented in docs/Architecture.md):
#  - top probability <  CONFIDENCE_THRESHOLD  -> label "Uncertain"
#  - second probability >= SECONDARY_THRESHOLD -> reported as secondary category
CONFIDENCE_THRESHOLD = 0.45
SECONDARY_THRESHOLD = 0.25
UNCERTAIN_LABEL = "Uncertain"

VECTORIZER_PARAMS = dict(ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=2)
CLASSIFIER_PARAMS = dict(C=10.0, max_iter=2000, random_state=42)


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(**VECTORIZER_PARAMS)),
        ("clf", LogisticRegression(**CLASSIFIER_PARAMS)),
    ])


class InquiryClassifier:
    """Wraps the trained pipeline and applies the confidence policy."""

    def __init__(self, pipeline: Pipeline,
                 threshold: float = CONFIDENCE_THRESHOLD,
                 secondary_threshold: float = SECONDARY_THRESHOLD):
        self.pipeline = pipeline
        self.threshold = threshold
        self.secondary_threshold = secondary_threshold

    @classmethod
    def load(cls, path: Path = MODEL_PATH, auto_train: bool = True) -> "InquiryClassifier":
        """Load the saved model. If it is missing or incompatible with the installed
        scikit-learn version, retrain from data/raw/inquiries.csv (takes seconds)."""
        try:
            with warnings.catch_warnings():
                # A pickle from another scikit-learn version only *warns*; treat that as unusable.
                warnings.simplefilter("error", InconsistentVersionWarning)
                return cls(joblib.load(path))
        except Exception:
            if not auto_train:
                raise
            from training.train_model import train_and_save  # lazy: avoids import cycle
            pipeline = train_and_save(verbose=False)
            return cls(pipeline)

    def predict(self, text: str) -> dict:
        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError("Inquiry text is empty after cleaning.")
        probs = self.pipeline.predict_proba([cleaned])[0]
        classes = list(self.pipeline.classes_)
        ranked = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
        top_cat, top_p = ranked[0]
        sec_cat, sec_p = ranked[1]
        is_uncertain = bool(top_p < self.threshold)
        secondary: Optional[str] = sec_cat if (not is_uncertain and sec_p >= self.secondary_threshold) else None
        if is_uncertain:
            label = UNCERTAIN_LABEL
        elif secondary:
            label = f"{top_cat} / {secondary}"
        else:
            label = top_cat
        return {
            "category": UNCERTAIN_LABEL if is_uncertain else top_cat,
            "top_category": top_cat,
            "confidence": round(float(top_p), 4),
            "is_uncertain": is_uncertain,
            "secondary_category": secondary,
            "display_label": label,
            "threshold": self.threshold,
            "probabilities": {c: round(float(p), 4) for c, p in ranked},
        }
