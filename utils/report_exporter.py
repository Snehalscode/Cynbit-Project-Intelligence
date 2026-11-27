"""Export an analysis (AnalysisResult.to_dict()) as Markdown or PDF."""
from __future__ import annotations

import io
from xml.sax.saxutils import escape

DISCLAIMER = ("This is a preliminary, automatically generated discovery document. Estimates and "
              "recommendations must be validated with the client before any commitment.")


def _bullets(items) -> str:
    return "\n".join(f"- {i}" for i in items) if items else "_None identified_"


def build_markdown(r: dict) -> str:
    c, q, x, b = r["classification"], r["requirements"], r["complexity"], r["blueprint"]
    ts = b["tech_stack"]
    lines = [
        "# Project Discovery Report",
        f"_Generated {r['created_at']} by Cynbit Project Intelligence - engine: {r['llm_mode']}_", "",
        f"> {DISCLAIMER}", "",
        "## Client inquiry", r["inquiry"], "",
        "## Classification",
        f"- **Category:** {c['display_label']}",
        f"- **Confidence:** {c['confidence']:.0%} (uncertain below {c['threshold']:.0%})",
        "- **Class probabilities:** " + ", ".join(f"{k} {v:.0%}" for k, v in c["probabilities"].items()), "",
        "## Summary", q["summary"], "",
        f"- **Business domain:** {q['business_domain']}",
        f"- **Platforms:** {', '.join(q['platforms']) or 'Not specified'}",
        f"- **Budget:** {q['budget'] or 'Not stated'}",
        f"- **Timeline:** {q['timeline'] or 'Not stated'}", "",
        "### Goals", _bullets(q["goals"]), "",
        "### Functional requirements", _bullets(q["functional_requirements"]), "",
        "### Non-functional requirements", _bullets(q["non_functional_requirements"]), "",
        "### Constraints", _bullets(q["constraints"]), "",
        "### Integrations", _bullets(q["integrations"]), "",
        "### AI opportunities", _bullets(q["ai_opportunities"]), "",
        "### Compliance considerations", _bullets(q["compliance_considerations"]), "",
        "## Complexity and urgency",
        f"- **Complexity:** {x['level']} (score {x['score']}/{x['max_score']}) - preliminary",
        f"- **Uncertainty:** {x['uncertainty']} - {x['uncertainty_reason']}",
        f"- **Urgency:** {x['urgency']} - {x['urgency_reason']}", "",
        "| Factor | Points | Reason |", "|---|---|---|",
        *[f"| {f['name']} | +{f['points']} | {f['reason']} |" for f in x["factors"]], "",
        "## Missing information", _bullets(q["missing_information"]), "",
        "## Technical blueprint",
        f"**Architecture:** {b['architecture_style']}", "", b["architecture_overview"], "",
        "### Recommended stack",
        f"- **Backend:** {ts['backend']}", f"- **Frontend:** {ts['frontend']}",
        f"- **Database:** {ts['database']}", f"- **AI/ML:** {ts['ai_ml'] or 'Not required by the stated needs'}",
        f"- **Infrastructure:** {ts['infrastructure']}",
        f"- **Integrations:** {', '.join(ts['integrations']) or 'None identified'}",
        f"- **Rationale:** {ts['rationale']}", "",
        "### Components", _bullets([f"**{k['name']}** - {k['responsibility']}" for k in b["components"]]), "",
        "### Implementation roadmap",
        *[f"{i}. **{p['name']}** ({p['duration_weeks']} wk): {'; '.join(p['deliverables'])}"
          for i, p in enumerate(b["roadmap"], 1)],
        f"\n_Indicative total: {sum(p['duration_weeks'] for p in b['roadmap'])} weeks_", "",
        "### Risks and mitigations",
        _bullets([f"**{k['risk']}** - {k['mitigation']}" for k in b["risks"]]), "",
        "### Assumptions", _bullets(b["assumptions"]), "",
        "### Open questions for the client", _bullets(b["open_questions"]), "",
    ]
    if r.get("warnings"):
        lines += ["## Warnings", _bullets(r["warnings"]), ""]
    return "\n".join(lines)


def build_pdf(r: dict) -> bytes:
    """Render the report as a PDF with reportlab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    c, q, x, b = r["classification"], r["requirements"], r["complexity"], r["blueprint"]
    ts = b["tech_stack"]
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=20, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=colors.HexColor("#1F4E94"), spaceBefore=10)
    h3 = ParagraphStyle("h3", parent=ss["Heading3"], spaceBefore=6)
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("small", parent=body, fontSize=8, textColor=colors.grey)
    P = lambda t, s=body: Paragraph(escape(str(t)), s)  # noqa: E731

    def bullets(items):
        if not items:
            return P("None identified")
        return ListFlowable([ListItem(P(i), leftIndent=10) for i in items], bulletType="bullet", start="-")

    def table(rows, widths):
        t = Table([[P(cell) for cell in row] for row in rows], colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE8F7")),
                               ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        return t

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm, title="Project Discovery Report")
    s = [P("Project Discovery Report", h1),
         P(f"Generated {r['created_at']} | Cynbit Project Intelligence | engine: {r['llm_mode']}", small),
         Spacer(1, 4), P(DISCLAIMER, small),
         P("Client inquiry", h2), P(r["inquiry"]),
         P("Classification", h2),
         P(f"Category: {c['display_label']}  |  Confidence: {c['confidence']:.0%}"),
         P("Probabilities: " + ", ".join(f"{k} {v:.0%}" for k, v in c["probabilities"].items()), small),
         P("Summary", h2), P(q["summary"]),
         P(f"Domain: {q['business_domain']}  |  Platforms: {', '.join(q['platforms']) or 'n/a'}  |  "
           f"Budget: {q['budget'] or 'not stated'}  |  Timeline: {q['timeline'] or 'not stated'}"),
         P("Goals", h3), bullets(q["goals"]),
         P("Functional requirements", h3), bullets(q["functional_requirements"]),
         P("Non-functional requirements", h3), bullets(q["non_functional_requirements"]),
         P("Constraints", h3), bullets(q["constraints"]),
         P("Integrations", h3), bullets(q["integrations"]),
         P("AI opportunities", h3), bullets(q["ai_opportunities"]),
         P("Compliance considerations", h3), bullets(q["compliance_considerations"]),
         P("Complexity and urgency", h2),
         P(f"Complexity: {x['level']} (score {x['score']}/{x['max_score']}, preliminary)  |  "
           f"Uncertainty: {x['uncertainty']}  |  Urgency: {x['urgency']}"),
         P(x["uncertainty_reason"], small)]
    if x["factors"]:
        s.append(table([["Factor", "Points", "Reason"]] +
                       [[f["name"], f"+{f['points']}", f["reason"]] for f in x["factors"]],
                       [45 * mm, 18 * mm, 105 * mm]))
    s += [P("Missing information", h2), bullets(q["missing_information"]),
          P("Technical blueprint", h2), P(f"Architecture: {b['architecture_style']}"), P(b["architecture_overview"]),
          P("Recommended stack", h3),
          table([["Layer", "Recommendation"], ["Backend", ts["backend"]], ["Frontend", ts["frontend"]],
                 ["Database", ts["database"]], ["AI/ML", ts["ai_ml"] or "Not required by stated needs"],
                 ["Infrastructure", ts["infrastructure"]],
                 ["Integrations", ", ".join(ts["integrations"]) or "None identified"]],
                [32 * mm, 136 * mm]),
          P(f"Rationale: {ts['rationale']}", small),
          P("Components", h3), bullets([f"{k['name']} - {k['responsibility']}" for k in b["components"]]),
          P("Implementation roadmap", h3),
          table([["Phase", "Weeks", "Deliverables"]] +
                [[p["name"], str(p["duration_weeks"]), "; ".join(p["deliverables"])] for p in b["roadmap"]],
                [55 * mm, 15 * mm, 98 * mm]),
          P(f"Indicative total: {sum(p['duration_weeks'] for p in b['roadmap'])} weeks", small),
          P("Risks and mitigations", h3), bullets([f"{k['risk']} - {k['mitigation']}" for k in b["risks"]]),
          P("Assumptions", h3), bullets(b["assumptions"]),
          P("Open questions for the client", h3), bullets(b["open_questions"])]
    if r.get("warnings"):
        s += [P("Warnings", h3), bullets(r["warnings"])]
    doc.build(s)
    return buf.getvalue()
