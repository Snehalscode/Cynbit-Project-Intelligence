"""Stage 6: LLM technical blueprint generation, grounded in the extracted requirements."""
from __future__ import annotations

import json

from src.validator import Blueprint, ExtractedRequirements, validated_llm_call

SYSTEM_PROMPT = """You are a pragmatic solutions architect producing a PRELIMINARY technical blueprint
for a software project proposal. Rules:
- Ground every recommendation in the supplied requirements; recommendations must differ when requirements differ.
- Do not recommend AI/ML unless 'ai_opportunities' is non-empty, and state that feasibility depends on data.
- Prefer mainstream, maintainable technologies and justify the stack briefly in 'rationale'.
- Scale roadmap length and architecture weight to the stated complexity level.
- Include risks with mitigations and open questions derived from 'missing_information'.
- Do not invent facts about the client. Respond with ONE JSON object only (no markdown fences)."""

SCHEMA_TEXT = """{
  "architecture_style": "string",
  "architecture_overview": "2-4 sentences",
  "components": [{"name": "...", "responsibility": "..."}],
  "tech_stack": {"backend": "...", "frontend": "...", "database": "...", "ai_ml": "string or null",
                 "infrastructure": "...", "integrations": ["..."], "rationale": "..."},
  "roadmap": [{"name": "phase", "duration_weeks": 2, "deliverables": ["..."]}],
  "risks": [{"risk": "...", "mitigation": "..."}],
  "assumptions": ["..."],
  "open_questions": ["..."]
}"""


def build_prompt(inquiry: str, requirements: dict, classification: dict, complexity: dict) -> str:
    return (
        f"ORIGINAL INQUIRY:\n\"\"\"\n{inquiry}\n\"\"\"\n\n"
        f"PROJECT CATEGORY: {classification.get('display_label')} "
        f"(confidence {classification.get('confidence'):.0%})\n"
        f"COMPLEXITY: {complexity.get('level')} (score {complexity.get('score')}/{complexity.get('max_score')}), "
        f"uncertainty {complexity.get('uncertainty')}\n\n"
        f"EXTRACTED REQUIREMENTS (JSON):\n{json.dumps(requirements, indent=2)}\n\n"
        f"Return JSON with exactly this shape:\n{SCHEMA_TEXT}")


def generate_blueprint(inquiry: str, requirements: ExtractedRequirements, classification: dict,
                       complexity: dict, llm) -> Blueprint:
    req_dict = requirements.model_dump()
    context = {"inquiry": inquiry, "requirements": req_dict,
               "classification": classification, "complexity": complexity}
    return validated_llm_call(llm, "blueprint", SYSTEM_PROMPT,
                              build_prompt(inquiry, req_dict, classification, complexity),
                              context, Blueprint)
