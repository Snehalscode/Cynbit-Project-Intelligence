"""Pydantic schemas for structured AI output, input validation, and the
validate-and-retry loop used for every LLM call."""
from __future__ import annotations

import json
import re
from typing import Any, List, Optional, Type, TypeVar

from pydantic import BaseModel, Field, ValidationError

MIN_INQUIRY_CHARS = 15
MAX_INQUIRY_CHARS = 5000
MAX_RETRIES = 2  # retries after the first attempt


class InquiryValidationError(ValueError):
    """The user's inquiry text is unusable."""


class AnalysisError(RuntimeError):
    """LLM output could not be turned into a valid structure after all retries."""


# ----------------------------------------------------------------------------- schemas
class ExtractedRequirements(BaseModel):
    summary: str
    business_domain: str
    goals: List[str] = Field(default_factory=list)
    functional_requirements: List[str] = Field(default_factory=list)
    non_functional_requirements: List[str] = Field(default_factory=list)
    constraints: List[str] = Field(default_factory=list)
    platforms: List[str] = Field(default_factory=list)
    integrations: List[str] = Field(default_factory=list)
    ai_opportunities: List[str] = Field(default_factory=list)
    compliance_considerations: List[str] = Field(default_factory=list)
    timeline: Optional[str] = None
    budget: Optional[str] = None
    missing_information: List[str] = Field(default_factory=list)


class Component(BaseModel):
    name: str
    responsibility: str


class TechStack(BaseModel):
    backend: str
    frontend: str
    database: str
    ai_ml: Optional[str] = None
    infrastructure: str
    integrations: List[str] = Field(default_factory=list)
    rationale: str = ""


class Phase(BaseModel):
    name: str
    duration_weeks: int
    deliverables: List[str] = Field(default_factory=list)


class Risk(BaseModel):
    risk: str
    mitigation: str


class Blueprint(BaseModel):
    architecture_style: str
    architecture_overview: str
    components: List[Component] = Field(default_factory=list)
    tech_stack: TechStack
    roadmap: List[Phase] = Field(default_factory=list)
    risks: List[Risk] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)
    open_questions: List[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- utilities
def validate_inquiry(text: Any) -> str:
    """Return the stripped inquiry or raise InquiryValidationError."""
    if not isinstance(text, str) or not text.strip():
        raise InquiryValidationError("Please enter a project description.")
    text = text.strip()
    if len(text) < MIN_INQUIRY_CHARS:
        raise InquiryValidationError(
            f"The inquiry is too short ({len(text)} characters). Describe the need in at least "
            f"{MIN_INQUIRY_CHARS} characters.")
    if len(text) > MAX_INQUIRY_CHARS:
        raise InquiryValidationError(f"The inquiry is too long (max {MAX_INQUIRY_CHARS} characters).")
    if not re.search(r"[A-Za-z]{3,}", text):
        raise InquiryValidationError("The inquiry does not appear to contain readable text.")
    return text


def extract_json_text(raw: str) -> str:
    """Pull the JSON object out of a model response (handles ``` fences and chatter)."""
    if not isinstance(raw, str):
        raise ValueError("LLM response was not text.")
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object found in the response.")
    return text[start:end + 1]


def _drop_nulls(obj: Any) -> Any:
    """LLMs often return null for empty lists; dropping nulls lets schema defaults apply."""
    if isinstance(obj, dict):
        return {k: _drop_nulls(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_drop_nulls(v) for v in obj if v is not None]
    return obj


M = TypeVar("M", bound=BaseModel)


def parse_and_validate(raw: str, model_cls: Type[M]) -> M:
    data = json.loads(extract_json_text(raw))
    if not isinstance(data, dict):
        raise ValueError("Top-level JSON value must be an object.")
    return model_cls.model_validate(_drop_nulls(data))


def validated_llm_call(llm, task: str, system: str, user: str, context: Optional[dict],
                       model_cls: Type[M], max_retries: int = MAX_RETRIES) -> M:
    """Call the LLM, validate against `model_cls`, and on failure retry with the
    validation error appended so the model can correct itself."""
    prompt, last_error = user, None
    for attempt in range(max_retries + 1):
        raw = llm.generate(task=task, system=system, user=prompt, context=context)
        try:
            return parse_and_validate(raw, model_cls)
        except (ValueError, ValidationError) as exc:  # JSONDecodeError and ValidationError are ValueErrors
            last_error = exc
            prompt = (f"{user}\n\nYour previous response was INVALID: {str(exc)[:800]}\n"
                      "Return ONLY a corrected JSON object that matches the schema exactly. "
                      "No markdown, no commentary.")
    raise AnalysisError(
        f"The AI response for '{task}' failed validation after {max_retries + 1} attempts: {last_error}")
