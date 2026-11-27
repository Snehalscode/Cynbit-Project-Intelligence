"""Rule-based complexity and urgency estimation. This is deliberately NOT machine
learning: every point awarded is traceable to a rule listed in RULES (also documented in
docs/Architecture.md)."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import List

RULES = [
    "Scope: 3-4 functional requirements +1, 5-7 +2, 8+ +3",
    "Integrations: 1 +1, 2 +2, 3+ +3",
    "AI/ML components: 1 +2, 2+ +3",
    "Data risk: AI requested but data availability unknown +1",
    "Real-time / live data processing +1",
    "Compliance or regulated data +2",
    "Multiple platforms (web + mobile) +1",
    "Scale signals (enterprise, multi-branch, thousands+, multi-region) +1",
    "Ambiguity: 5+ missing-information items +1",
]
MAX_SCORE = 3 + 3 + 3 + 1 + 1 + 2 + 1 + 1 + 1  # 16
LOW_MAX, MEDIUM_MAX = 3, 7  # Low 0-3, Medium 4-7, High 8+


@dataclass
class Factor:
    name: str
    points: int
    reason: str


@dataclass
class ComplexityAssessment:
    level: str
    score: int
    max_score: int
    factors: List[Factor] = field(default_factory=list)
    uncertainty: str = "Medium"
    uncertainty_reason: str = ""
    urgency: str = "Unspecified"
    urgency_reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _tier(n: int, tiers) -> int:
    pts = 0
    for threshold, p in tiers:
        if n >= threshold:
            pts = p
    return pts


def estimate_urgency(timeline: str | None, inquiry: str = "") -> tuple[str, str]:
    text = f"{timeline or ''} {inquiry}".lower()
    if re.search(r"asap|urgent|immediately|right away|critical", text):
        return "High", "Inquiry signals urgency (e.g. ASAP / urgent)."
    m = re.search(r"(\d+)\s*(?:-\s*\d+\s*)?(day|week|month)s?", text)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        weeks = n / 7 if unit == "day" else n if unit == "week" else n * 4.3
        if weeks <= 4:
            return "High", f"Requested delivery within about {n} {unit}(s)."
        if weeks <= 14:
            return "Medium", f"Requested delivery within about {n} {unit}(s)."
        return "Low", f"Requested delivery in about {n} {unit}(s)."
    if re.search(r"next week|end of (the )?month", text):
        return "High", "Short deadline mentioned."
    if re.search(r"next quarter|end of (the )?quarter", text):
        return "Medium", "Quarter-level deadline mentioned."
    return "Unspecified", "No timeline given; ask the client."


def estimate_complexity(req: dict, inquiry: str = "", classification: dict | None = None) -> ComplexityAssessment:
    """`req` is ExtractedRequirements.model_dump()."""
    classification = classification or {}
    factors: List[Factor] = []

    def add(name, pts, reason):
        if pts:
            factors.append(Factor(name, pts, reason))

    funcs = req.get("functional_requirements", [])
    integ = req.get("integrations", [])
    ai = req.get("ai_opportunities", [])
    missing = req.get("missing_information", [])
    platforms = [p.lower() for p in req.get("platforms", [])]
    blob = " ".join(funcs + req.get("non_functional_requirements", []) + [inquiry]).lower()

    add("Scope", _tier(len(funcs), [(3, 1), (5, 2), (8, 3)]), f"{len(funcs)} functional requirements")
    add("Integrations", _tier(len(integ), [(1, 1), (2, 2), (3, 3)]), f"{len(integ)} external integrations")
    add("AI/ML components", _tier(len(ai), [(1, 2), (2, 3)]), f"{len(ai)} AI/ML capability(ies)")
    if ai and any(re.search(r"\bdata\b", m, re.I) for m in missing):
        add("Data risk", 1, "AI requested but data availability is unknown")
    if re.search(r"real-?time|live (?:data|updates?|tracking|feed|location)|streaming|\bgps\b", blob):
        add("Real-time processing", 1, "Live / real-time data handling needed")
    if req.get("compliance_considerations"):
        add("Compliance", 2, "; ".join(req["compliance_considerations"][:2]))
    if "web" in platforms and "mobile" in platforms:
        add("Multiple platforms", 1, "Web and mobile both required")
    if re.search(r"enterprise|multi-?tenant|multi-?region|branches|nationwide|thousands|millions|\b\d{3,}\s*(?:users|stores|vehicles)",
                 blob):
        add("Scale", 1, "Scale indicators in the inquiry")
    if len(missing) >= 5:
        add("Ambiguity", 1, f"{len(missing)} requirements still unclear")

    score = sum(f.points for f in factors)
    level = "Low" if score <= LOW_MAX else "Medium" if score <= MEDIUM_MAX else "High"

    uncertain_cls = bool(classification.get("is_uncertain"))
    if len(missing) >= 6 or uncertain_cls:
        unc = "High"
        why = ("Classification confidence is low." if uncertain_cls else
               f"{len(missing)} key details are missing, so the estimate could move significantly.")
    elif len(missing) >= 3:
        unc, why = "Medium", f"{len(missing)} details are still missing."
    else:
        unc, why = "Low", "Most key details were provided."

    urgency, urgency_reason = estimate_urgency(req.get("timeline"), inquiry)
    return ComplexityAssessment(level=level, score=score, max_score=MAX_SCORE, factors=factors,
                                uncertainty=unc, uncertainty_reason=why,
                                urgency=urgency, urgency_reason=urgency_reason)
