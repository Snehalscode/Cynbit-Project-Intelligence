"""Cynbit Project Intelligence - Streamlit app.  Run:  streamlit run app.py"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from utils.helpers import EXAMPLES, load_env, slugify, timestamp_slug

load_env()

from src.classifier import InquiryClassifier  # noqa: E402  (after env load)
from src.inquiry_analyzer import InquiryAnalyzer  # noqa: E402
from src.llm_client import LLMClient, LLMError  # noqa: E402
from src.validator import AnalysisError, InquiryValidationError  # noqa: E402
from utils import storage  # noqa: E402
from utils.report_exporter import build_markdown, build_pdf  # noqa: E402

ROOT = Path(__file__).resolve().parent
PAGES = ["Overview", "Analyze Project", "AI Insights", "Technical Blueprint", "Model Performance", "Export Report"]

st.set_page_config(page_title="Cynbit Project Intelligence", page_icon="🧭", layout="wide")


@st.cache_resource(show_spinner="Loading classifier...")
def get_analyzer() -> InquiryAnalyzer:
    try:
        llm = LLMClient()
    except LLMError:
        llm = LLMClient(mode="mock")
    return InquiryAnalyzer(classifier=InquiryClassifier.load(), llm=llm)


def current_result():
    return st.session_state.get("result")


def need_result() -> bool:
    if current_result() is None:
        st.info("No analysis yet. Go to **Analyze Project** and run one (or load a past one from Overview).")
        return False
    return True


def bullet_list(items, empty="None identified"):
    if not items:
        st.caption(empty)
    for i in items:
        st.markdown(f"- {i}")


# ------------------------------------------------------------------------------ pages
def page_overview():
    st.title("🧭 Cynbit Project Intelligence")
    st.caption("Turn unstructured client inquiries into structured project discovery documents.")
    stats = storage.summary_stats()
    c1, c2, c3 = st.columns(3)
    c1.metric("Inquiries analysed", stats["total"])
    c2.metric("Average classifier confidence", f"{stats['avg_confidence']:.0%}")
    c3.metric("High-complexity projects", stats["by_complexity"].get("High", 0))
    if stats["total"] == 0:
        st.info("Nothing analysed yet. Open **Analyze Project** to run your first inquiry.")
        return
    left, right = st.columns(2)
    with left:
        st.subheader("By category")
        st.bar_chart(pd.Series(stats["by_category"], name="inquiries"))
    with right:
        st.subheader("By complexity")
        st.bar_chart(pd.Series(stats["by_complexity"], name="inquiries"))
    st.subheader("Recent analyses")
    rows = storage.list_analyses(limit=25)
    df = pd.DataFrame(rows)
    df["confidence"] = df["confidence"].map(lambda x: f"{x:.0%}")
    df["inquiry"] = df["inquiry"].str.slice(0, 90)
    st.dataframe(df[["id", "created_at", "inquiry", "category", "confidence", "complexity", "llm_mode"]],
                 hide_index=True)
    pick = st.number_input("Load a past analysis by id", min_value=0, value=0, step=1)
    if st.button("Load analysis") and pick:
        res = storage.get_analysis(int(pick))
        if res:
            st.session_state["result"] = res
            st.success("Loaded. Open AI Insights, Technical Blueprint or Export Report.")
        else:
            st.error("No analysis with that id.")


def page_analyze():
    st.title("Analyze Project")
    analyzer = get_analyzer()
    st.caption(f"Engine: **{analyzer.llm.describe()}**" +
               ("" if analyzer.llm.is_live else
                " - set ANTHROPIC_API_KEY to use the live LLM; the offline engine is shallower."))
    choice = st.selectbox("Start from an example (optional)", ["(write my own)"] + list(EXAMPLES))
    default = EXAMPLES.get(choice, "")
    text = st.text_area("Client inquiry", value=default, height=170, key=f"inq_{choice}",
                        placeholder="Describe the business problem, project idea or requirement...")
    if st.button("Run analysis", type="primary"):
        try:
            with st.spinner("Analysing inquiry..."):
                result = analyzer.analyze(text).to_dict()
            storage.save_analysis(result)
            st.session_state["result"] = result
        except InquiryValidationError as e:
            st.warning(str(e))
            return
        except (AnalysisError, LLMError) as e:
            st.error(f"The analysis could not be completed: {e}")
            return
        except Exception as e:  # last-resort guard so the UI never shows a stack trace
            st.error(f"Unexpected error: {type(e).__name__}: {e}")
            return
    res = current_result()
    if res:
        st.success(f"Done: {res['classification']['display_label']} | "
                   f"{res['complexity']['level']} complexity. See **AI Insights** and **Technical Blueprint**.")
        for w in res["warnings"]:
            st.warning(w)


def page_insights():
    st.title("AI Insights")
    if not need_result():
        return
    r = current_result()
    c, q, x = r["classification"], r["requirements"], r["complexity"]
    for w in r["warnings"]:
        st.warning(w)
    a, b, d, e = st.columns(4)
    a.metric("Predicted category", c["display_label"])
    b.metric("Confidence", f"{c['confidence']:.0%}")
    d.metric("Complexity (preliminary)", f"{x['level']} ({x['score']}/{x['max_score']})")
    e.metric("Urgency", x["urgency"])
    st.caption(f"Engine: {r['llm_mode']} | Classification uncertain below {c['threshold']:.0%}")
    st.subheader("Summary")
    st.write(q["summary"])
    st.write(f"**Domain:** {q['business_domain']}  |  **Platforms:** {', '.join(q['platforms']) or 'not specified'}  "
             f"|  **Budget:** {q['budget'] or 'not stated'}  |  **Timeline:** {q['timeline'] or 'not stated'}")
    t1, t2, t3, t4 = st.tabs(["Requirements", "Complexity", "Missing information", "Class probabilities"])
    with t1:
        l, rr = st.columns(2)
        with l:
            st.markdown("**Goals**"); bullet_list(q["goals"])
            st.markdown("**Functional requirements**"); bullet_list(q["functional_requirements"])
            st.markdown("**Constraints**"); bullet_list(q["constraints"])
        with rr:
            st.markdown("**Non-functional requirements**"); bullet_list(q["non_functional_requirements"])
            st.markdown("**Integrations**"); bullet_list(q["integrations"])
            st.markdown("**AI opportunities**"); bullet_list(q["ai_opportunities"], "No clear AI use case in the stated needs")
            st.markdown("**Compliance**"); bullet_list(q["compliance_considerations"])
    with t2:
        st.write(f"**Uncertainty: {x['uncertainty']}** - {x['uncertainty_reason']}")
        st.write(f"**Urgency: {x['urgency']}** - {x['urgency_reason']}")
        if x["factors"]:
            st.dataframe(pd.DataFrame(x["factors"]).rename(columns=str.title), hide_index=True)
        st.progress(min(1.0, x["score"] / x["max_score"]), text=f"Score {x['score']} of {x['max_score']}")
        st.caption("Rule-based (not ML): Low 0-3, Medium 4-7, High 8+. Rules are listed in docs/Architecture.md.")
    with t3:
        bullet_list(q["missing_information"], "Nothing obvious is missing")
    with t4:
        st.bar_chart(pd.Series(c["probabilities"], name="probability"))


def page_blueprint():
    st.title("Technical Blueprint")
    if not need_result():
        return
    b = current_result()["blueprint"]
    ts = b["tech_stack"]
    st.subheader(b["architecture_style"])
    st.write(b["architecture_overview"])
    st.subheader("Recommended stack")
    st.table(pd.DataFrame([
        ("Backend", ts["backend"]), ("Frontend", ts["frontend"]), ("Database", ts["database"]),
        ("AI/ML", ts["ai_ml"] or "Not required by the stated needs"),
        ("Infrastructure", ts["infrastructure"]),
        ("Integrations", ", ".join(ts["integrations"]) or "None identified")],
        columns=["Layer", "Recommendation"]).set_index("Layer"))
    st.caption(ts["rationale"])
    st.subheader("Components")
    st.table(pd.DataFrame(b["components"]).rename(columns=str.title).set_index("Name"))
    st.subheader("Implementation roadmap")
    road = pd.DataFrame([{"Phase": p["name"], "Weeks": p["duration_weeks"],
                          "Deliverables": "; ".join(p["deliverables"])} for p in b["roadmap"]])
    st.table(road.set_index("Phase"))
    st.caption(f"Indicative total: {road['Weeks'].sum()} weeks (preliminary).")
    l, r = st.columns(2)
    with l:
        st.subheader("Risks")
        for k in b["risks"]:
            st.markdown(f"- **{k['risk']}**  \n  Mitigation: {k['mitigation']}")
    with r:
        st.subheader("Open questions")
        bullet_list(b["open_questions"])
        st.subheader("Assumptions")
        bullet_list(b["assumptions"])


def page_performance():
    st.title("Model Performance")
    path = ROOT / "evaluation" / "metrics.json"
    if not path.exists():
        st.warning("No metrics found. Run `python training/train_model.py` then `python training/evaluate_model.py`.")
        return
    m = json.loads(path.read_text(encoding="utf-8"))
    st.caption(m["model"] + f" | evaluated {m['generated_at']}")
    st.warning("The classifier is trained on synthetic data and is **not production-ready**. "
               "The hand-written set is the more honest estimate (small sample: wide uncertainty).")
    cols = st.columns(2)
    for col, key, label in [(cols[0], "synthetic_test", "Synthetic held-out split"),
                            (cols[1], "handwritten_test", "Hand-written set (never trained on)")]:
        s = m[key]
        with col:
            st.subheader(label)
            st.caption(f"n = {s['n_samples']}")
            a, b2, c2, d2 = st.columns(4)
            a.metric("Accuracy", f"{s['accuracy']:.1%}")
            b2.metric("Precision", f"{s['macro_precision']:.1%}")
            c2.metric("Recall", f"{s['macro_recall']:.1%}")
            d2.metric("F1", f"{s['macro_f1']:.1%}")
            st.dataframe(pd.DataFrame(s["per_class"]).T.round(3))
            cp = s["confidence_policy"]
            st.caption(f"Confidence rule (<{cp['threshold']:.0%} = Uncertain): {cp['n_uncertain']} of "
                       f"{s['n_samples']} flagged; accuracy when confident {cp['accuracy_when_confident']}, "
                       f"when flagged {cp['accuracy_when_uncertain']}.")
    img = ROOT / "evaluation" / "confusion_matrix.png"
    if img.exists():
        st.image(str(img), caption="Confusion matrices")


def page_export():
    st.title("Export Report")
    if not need_result():
        return
    r = current_result()
    md = build_markdown(r)
    name = f"discovery-{slugify(r['requirements']['business_domain'])}-{timestamp_slug()}"
    c1, c2 = st.columns(2)
    c1.download_button("Download Markdown", md, file_name=f"{name}.md", mime="text/markdown")
    try:
        c2.download_button("Download PDF", build_pdf(r), file_name=f"{name}.pdf", mime="application/pdf")
    except Exception as e:
        c2.warning(f"PDF export unavailable: {e}")
    with st.expander("Preview report", expanded=True):
        st.markdown(md)


PAGE_FUNCS = {"Overview": page_overview, "Analyze Project": page_analyze, "AI Insights": page_insights,
              "Technical Blueprint": page_blueprint, "Model Performance": page_performance,
              "Export Report": page_export}

with st.sidebar:
    st.header("Cynbit")
    page = st.radio("Navigate", PAGES)
    st.caption("Preliminary analysis only. Validate with the client before committing.")

PAGE_FUNCS[page]()
