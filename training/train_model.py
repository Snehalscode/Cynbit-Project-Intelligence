"""Train the inquiry classifier.

Run from the project root:   python training/train_model.py
Steps: load raw data -> clean -> save cleaned CSV -> stratified split -> 5-fold CV on the
training portion -> fit on training portion -> save pipeline (+ vectorizer).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.classifier import MODEL_PATH, VECTORIZER_PATH, build_pipeline
from src.preprocessing import (CLEANED_PATH, RAW_PATH, clean_dataset, load_raw,
                               split_dataset)


def prepare_data(save_cleaned: bool = True):
    if not RAW_PATH.exists():
        from data.generate_synthetic import main as generate  # noqa: F401
        generate()
    df = clean_dataset(load_raw())
    if save_cleaned:
        CLEANED_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(CLEANED_PATH, index=False)
    return df


def train_and_save(verbose: bool = True):
    df = prepare_data(save_cleaned=verbose)
    train_df, test_df = split_dataset(df)
    pipeline = build_pipeline()

    if verbose:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(build_pipeline(), train_df["clean_text"], train_df["category"],
                                 cv=cv, scoring="f1_macro")
        print(f"5-fold CV macro-F1 (train portion): {np.mean(scores):.3f} +/- {np.std(scores):.3f}")

    pipeline.fit(train_df["clean_text"], train_df["category"])
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    joblib.dump(pipeline.named_steps["tfidf"], VECTORIZER_PATH)
    if verbose:
        print(f"Trained on {len(train_df)} rows; held-out synthetic test rows: {len(test_df)}")
        print(f"Saved pipeline -> {MODEL_PATH}")
        print(f"Saved vectorizer -> {VECTORIZER_PATH}")
    return pipeline


if __name__ == "__main__":
    train_and_save()
