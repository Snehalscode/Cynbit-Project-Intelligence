"""Stage 4: LLM requirement extraction with schema validation."""
from __future__ import annotations

from src.validator import ExtractedRequirements, validated_llm_call

SYSTEM_PROMPT = """You are a senior business analyst at a software company. You read raw client
inquiries and extract structured requirements. Rules:
- Use ONLY information stated or clearly implied in the inquiry. Never invent budgets, dates, numbers or tools.
- If budget or timeline are not stated, use null.
- 'missing_information' must list the concrete details a project manager still has to ask the client
  (specific, not generic), most important first, max 8.
- 'ai_opportunities' lists places where AI/ML would genuinely help; use [] if none.
- Respond with ONE JSON object and nothing else (no markdown fences, no commentary)."""

SCHEMA_TEXT = """{
  "summary": "one sentence",
  "business_domain": "e.g. Logistics",
  "goals": ["..."],
  "functional_requirements": ["..."],
  "non_functional_requirements": ["..."],
  "constraints": ["..."],
  "platforms": ["web" | "mobile" | "desktop" | "api"],
  "integrations": ["external systems/APIs"],
  "ai_opportunities": ["..."],
  "compliance_considerations": ["..."],
  "timeline": "string or null",
  "budget": "string or null",
  "missing_information": ["..."]
}"""


def build_prompt(inquiry: str, classification: dict) -> str:
    if classification.get("is_uncertain"):
        cat_note = ("The automatic classifier was UNCERTAIN (top guess "
                    f"'{classification.get('top_category')}' at {classification.get('confidence'):.0%}). "
                    "Do not assume the category; note scope ambiguity in missing_information.")
    else:
        cat_note = (f"Automatic classifier prediction: {classification.get('display_label')} "
                    f"(confidence {classification.get('confidence'):.0%}).")
    return (f"CLIENT INQUIRY:\n\"\"\"\n{inquiry}\n\"\"\"\n\n{cat_note}\n\n"
            f"Return JSON with exactly this shape:\n{SCHEMA_TEXT}")


def extract_requirements(inquiry: str, classification: dict, llm) -> ExtractedRequirements:
    context = {"inquiry": inquiry, "classification": classification}
    return validated_llm_call(llm, "requirements", SYSTEM_PROMPT,
                              build_prompt(inquiry, classification), context, ExtractedRequirements)
