import os
import tempfile
from pathlib import Path

from src.classifier import InquiryClassifier
from src.complexity_estimator import estimate_complexity, estimate_urgency
from src.inquiry_analyzer import InquiryAnalyzer
from src.llm_client import LLMClient, LLMError
from src.validator import InquiryValidationError
from utils import storage
from utils.report_exporter import build_markdown, build_pdf

LOGISTICS = ("I need a web application for a logistics company to track delivery vehicles, monitor fuel "
             "consumption, predict delivery delays and notify customers automatically.")
LANDING = "Landing page for our new product launch, with email signup form and pricing section. Need it within a week."
CLOUD = ("AWS bill doubled last quarter and nobody knows why. We also deploy manually over FTP. "
         "Need automated pipelines, monitoring and cost optimisation, ideally within 6 weeks.")
MOBILE = "Our sales reps visit shops all day. They need an Android app to take orders offline and sync later."

_clf = InquiryClassifier.load()


def analyzer():
    return InquiryAnalyzer(classifier=_clf, llm=LLMClient(mode="mock"))


class DeadLiveLLM:
    """Pretends to be a live LLM whose API is down."""
    mode, is_live = "live", True
    def describe(self): return "dead"
    def generate(self, task, system, user, context=None):
        raise LLMError("simulated outage")


def test_end_to_end_structure():
    r = analyzer().analyze(LOGISTICS).to_dict()
    assert {"classification", "requirements", "complexity", "blueprint", "llm_mode"} <= set(r)
    assert r["requirements"]["business_domain"] == "Logistics"
    assert r["blueprint"]["tech_stack"]["backend"] and r["blueprint"]["roadmap"]


def test_logistics_example_matches_proposal_expectations():
    r = analyzer().analyze(LOGISTICS).to_dict()
    assert r["complexity"]["level"] == "High"
    assert r["blueprint"]["tech_stack"]["ai_ml"] is not None
    assert any("GPS" in i for i in r["requirements"]["integrations"])
    assert any("Notification" in i for i in r["requirements"]["integrations"])
    assert any("tracking hardware" in m.lower() for m in r["requirements"]["missing_information"])


def test_outputs_differ_between_inquiries():
    a = analyzer()
    stacks = {a.analyze(t).blueprint["tech_stack"]["frontend"] for t in (LOGISTICS, CLOUD, MOBILE)}
    assert len(stacks) == 3
    assert analyzer().analyze(LANDING).blueprint["tech_stack"]["ai_ml"] is None


def test_budget_and_timeline_extracted():
    r = analyzer().analyze("We want a web portal for our clinic. Budget is $15,000 and we need it in 3 months.")
    assert r.requirements["budget"] and "15" in r.requirements["budget"]
    assert r.requirements["timeline"] and "3 months" in r.requirements["timeline"]
    assert "Budget range or funding constraints" not in r.requirements["missing_information"]


def test_uncertain_classification_surfaces_warning():
    r = analyzer().analyze("help with stuff for my business please thanks")
    assert r.classification["is_uncertain"] and any("confidence is low" in w for w in r.warnings)


def test_invalid_input_rejected():
    for bad in ("", "short", "x" * 6000):
        try:
            analyzer().analyze(bad)
        except InquiryValidationError:
            continue
        raise AssertionError(f"accepted invalid input: {bad[:10]!r}")


def test_live_llm_failure_falls_back_to_offline_engine():
    a = InquiryAnalyzer(classifier=_clf, llm=DeadLiveLLM())
    r = a.analyze(LOGISTICS)
    assert r.llm_mode == "mock (fallback)"
    assert any("offline engine" in w for w in r.warnings)
    assert r.blueprint["roadmap"]


def test_complexity_rules_and_levels():
    low = estimate_complexity({"functional_requirements": ["a"]}).level
    assert low == "Low"
    big = {"functional_requirements": [f"f{i}" for i in range(8)], "integrations": ["a", "b", "c"],
           "ai_opportunities": ["x", "y"], "compliance_considerations": ["hipaa"],
           "platforms": ["web", "mobile"], "missing_information": ["m"] * 6}
    r = estimate_complexity(big)
    assert r.level == "High" and r.score <= r.max_score
    assert r.uncertainty == "High"
    assert sum(f.points for f in r.factors) == r.score


def test_urgency_rules():
    assert estimate_urgency("2 weeks")[0] == "High"
    assert estimate_urgency("3 months")[0] == "Medium"
    assert estimate_urgency("12 months")[0] == "Low"
    assert estimate_urgency(None, "need this ASAP")[0] == "High"
    assert estimate_urgency(None, "no deadline")[0] == "Unspecified"


def test_storage_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        db = Path(d) / "h.db"
        res = analyzer().analyze(LOGISTICS).to_dict()
        rid = storage.save_analysis(res, db)
        storage.save_analysis(analyzer().analyze(CLOUD).to_dict(), db)
        stats = storage.summary_stats(db)
        assert stats["total"] == 2 and sum(stats["by_category"].values()) == 2
        assert storage.get_analysis(rid, db)["inquiry"] == res["inquiry"]
        assert storage.get_analysis(9999, db) is None
        assert storage.list_analyses(db_path=db)[0]["id"] == rid + 1


def test_report_export_markdown_and_pdf():
    res = analyzer().analyze(LOGISTICS).to_dict()
    md = build_markdown(res)
    for section in ("## Classification", "## Complexity and urgency", "## Technical blueprint",
                    "### Implementation roadmap", "### Risks and mitigations", "preliminary"):
        assert section in md
    pdf = build_pdf(res)
    assert pdf[:4] == b"%PDF" and len(pdf) > 2000
