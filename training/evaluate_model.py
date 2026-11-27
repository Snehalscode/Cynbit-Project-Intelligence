"""Evaluate the trained classifier on (a) the held-out synthetic split and
(b) the hand-written set that is never used for training.

Run from the project root:   python training/evaluate_model.py
Outputs: evaluation/metrics.json and evaluation/confusion_matrix.png
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

from src.classifier import (CATEGORIES, CLASSIFIER_PARAMS, CONFIDENCE_THRESHOLD,
                            VECTORIZER_PARAMS, InquiryClassifier)
from src.preprocessing import (HANDWRITTEN_PATH, clean_dataset, load_raw,
                               split_dataset)

EVAL_DIR = ROOT / "evaluation"


def score(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=CATEGORIES,
                                                 average=None, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, labels=CATEGORIES,
                                                    average="macro", zero_division=0)
    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(mp), 4),
        "macro_recall": round(float(mr), 4),
        "macro_f1": round(float(mf), 4),
        "per_class": {c: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                          "f1": round(float(f[i]), 4)} for i, c in enumerate(CATEGORIES)},
    }


def confidence_report(y_true, probs, classes) -> dict:
    """How the 'Uncertain' rule behaves on a dataset."""
    top_idx = probs.argmax(axis=1)
    top_p = probs.max(axis=1)
    pred = np.array(classes)[top_idx]
    confident = top_p >= CONFIDENCE_THRESHOLD
    y = np.array(y_true)
    n_conf, n_unc = int(confident.sum()), int((~confident).sum())
    return {
        "threshold": CONFIDENCE_THRESHOLD,
        "n_confident": n_conf,
        "n_uncertain": n_unc,
        "coverage": round(n_conf / len(y), 4),
        "accuracy_when_confident": round(float((pred[confident] == y[confident]).mean()), 4) if n_conf else None,
        "accuracy_when_uncertain": round(float((pred[~confident] == y[~confident]).mean()), 4) if n_unc else None,
    }


def plot_matrices(results: list[tuple[str, list, list, float]]) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(7.5 * len(results), 6.8))
    for ax, (title, y_true, y_pred, acc) in zip(np.atleast_1d(axes), results):
        cm = confusion_matrix(y_true, y_pred, labels=CATEGORIES)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(CATEGORIES)), CATEGORIES, rotation=40, ha="right")
        ax.set_yticks(range(len(CATEGORIES)), CATEGORIES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{title}\naccuracy = {acc:.1%}")
        for i in range(len(CATEGORIES)):
            for j in range(len(CATEGORIES)):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "confusion_matrix.png", dpi=140)
    plt.close(fig)


def main() -> dict:
    clf = InquiryClassifier.load()
    pipe = clf.pipeline

    _, synth_test = split_dataset(clean_dataset(load_raw()))
    hand = clean_dataset(load_raw(HANDWRITTEN_PATH))

    out_sets, plots = {}, []
    for name, df in [("synthetic_test", synth_test), ("handwritten_test", hand)]:
        probs = pipe.predict_proba(df["clean_text"])
        pred = np.array(pipe.classes_)[probs.argmax(axis=1)]
        s = score(df["category"].tolist(), pred.tolist())
        s["confidence_policy"] = confidence_report(df["category"].tolist(), probs, pipe.classes_)
        out_sets[name] = s
        plots.append((f"{name.replace('_', ' ').title()} (n={len(df)})",
                      df["category"].tolist(), pred.tolist(), s["accuracy"]))

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": "TF-IDF (1-2 grams) + Logistic Regression (scikit-learn Pipeline)",
        "hyperparameters": {"tfidf": {k: str(v) for k, v in VECTORIZER_PARAMS.items()},
                            "logistic_regression": CLASSIFIER_PARAMS},
        "classes": CATEGORIES,
        **out_sets,
        "notes": [
            "Training data is synthetic (template generated). synthetic_test is a random split of it "
            "and is therefore optimistic.",
            "handwritten_test is a separate set of messy, realistic inquiries never used in training or "
            "tuning; treat it as the more honest estimate. It is small (60 rows), so expect wide "
            "uncertainty.",
            "The classifier is not production-ready.",
        ],
    }
    EVAL_DIR.mkdir(exist_ok=True)
    (EVAL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_matrices(plots)
    for name, s in out_sets.items():
        cp = s["confidence_policy"]
        print(f"{name:17s} n={s['n_samples']:4d} acc={s['accuracy']:.3f} macroF1={s['macro_f1']:.3f} "
              f"| confident {cp['n_confident']}/{s['n_samples']} acc_conf={cp['accuracy_when_confident']} "
              f"acc_unc={cp['accuracy_when_uncertain']}")
    return metrics


if __name__ == "__main__":
    main()
