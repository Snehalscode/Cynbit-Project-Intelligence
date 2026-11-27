"""Text cleaning and dataset helpers shared by training, evaluation and inference."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "inquiries.csv"
HANDWRITTEN_PATH = ROOT / "data" / "raw" / "handwritten_test.csv"
CLEANED_PATH = ROOT / "data" / "processed" / "cleaned_inquiries.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_NORMALISE = {
    "e-commerce": "ecommerce", "ci/cd": "cicd", "on-premise": "onpremise",
    "on-prem": "onprem", "e-signature": "esignature", "front-end": "frontend",
    "back-end": "backend", "&": " and ",
}


def clean_text(text: object) -> str:
    """Lower-case, strip URLs/emails/punctuation and normalise whitespace."""
    if not isinstance(text, str):
        return ""
    t = text.lower()
    t = _URL_RE.sub(" ", t)
    t = _EMAIL_RE.sub(" ", t)
    for old, new in _NORMALISE.items():
        t = t.replace(old, new)
    t = re.sub(r"[^a-z0-9+# ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def tokenize(text: str) -> list[str]:
    """Whitespace tokenisation of cleaned text (TF-IDF performs its own final tokenising)."""
    return clean_text(text).split()


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {"text", "category"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return df.dropna(subset=["text", "category"]).drop_duplicates(subset="text").reset_index(drop=True)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["clean_text"] = out["text"].map(clean_text)
    out = out[out["clean_text"].str.len() > 0].reset_index(drop=True)
    return out


def split_dataset(df: pd.DataFrame):
    """Deterministic stratified split, identical in training and evaluation."""
    return train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["category"]
    )
