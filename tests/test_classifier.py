import json
from pathlib import Path

from src.classifier import (CATEGORIES, CONFIDENCE_THRESHOLD, UNCERTAIN_LABEL, InquiryClassifier)
from src.preprocessing import clean_text

CLEAR_CASES = {
    "We need an Android and iOS mobile app for our delivery riders with push notifications.": "Mobile Development",
    "Set up CI/CD pipelines and migrate our servers to AWS using Terraform and Kubernetes.": "Cloud/DevOps",
    "Build Power BI dashboards and KPI reporting on sales for management.": "Data Analytics",
    "A machine learning model to predict customer churn from our historical data.": "AI/ML",
    "Automate invoice processing between Tally and our accounts, no manual data entry.": "Automation",
}


def get_clf():
    return InquiryClassifier.load()


def test_clean_text_normalises():
    assert clean_text("  Check https://x.com E-Commerce!!  CI/CD  ") == "check ecommerce cicd"
    assert clean_text(None) == ""


def test_prediction_structure_and_probabilities():
    r = get_clf().predict("We want a web application to manage orders.")
    assert set(r["probabilities"]) == set(CATEGORIES)
    assert abs(sum(r["probabilities"].values()) - 1.0) < 0.01
    assert 0.0 <= r["confidence"] <= 1.0
    assert r["top_category"] in CATEGORIES


def test_clear_inquiries_classified_correctly():
    clf = get_clf()
    for text, expected in CLEAR_CASES.items():
        r = clf.predict(text)
        assert r["top_category"] == expected, (text, r["probabilities"])
        assert not r["is_uncertain"], (text, r["confidence"])


def test_vague_inquiry_flagged_uncertain():
    r = get_clf().predict("help with stuff for my business please thanks")
    assert r["is_uncertain"] is True
    assert r["category"] == UNCERTAIN_LABEL
    assert r["confidence"] < CONFIDENCE_THRESHOLD


def test_threshold_behaviour():
    base = get_clf().pipeline
    always_uncertain = InquiryClassifier(base, threshold=0.999)
    never_uncertain = InquiryClassifier(base, threshold=0.0)
    text = "We want a web application to manage orders."
    assert always_uncertain.predict(text)["is_uncertain"] is True
    assert never_uncertain.predict(text)["is_uncertain"] is False


def test_secondary_category_only_when_confident_and_close():
    base = get_clf().pipeline
    r = InquiryClassifier(base, threshold=0.0, secondary_threshold=0.0).predict("a website with a dashboard")
    assert r["secondary_category"] is not None and "/" in r["display_label"]
    r2 = InquiryClassifier(base, threshold=0.0, secondary_threshold=1.01).predict("a website with a dashboard")
    assert r2["secondary_category"] is None


def test_empty_text_rejected():
    try:
        get_clf().predict("  !!! ")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_saved_metrics_are_consistent():
    path = Path(__file__).resolve().parents[1] / "evaluation" / "metrics.json"
    if not path.exists():
        return
    m = json.loads(path.read_text())
    assert m["handwritten_test"]["n_samples"] >= 50
    assert 0.0 <= m["handwritten_test"]["accuracy"] <= 1.0
