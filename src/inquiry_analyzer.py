"""Pipeline orchestrator: classify -> extract -> estimate -> blueprint.

If the live LLM fails (network, quota, invalid output after retries) the analyzer falls back
to the offline engine and records a visible warning, so the app never hard-fails on AI errors.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

from src.blueprint_generator import generate_blueprint
from src.classifier import InquiryClassifier
from src.complexity_estimator import estimate_complexity
from src.llm_client import LLMClient, LLMError
from src.requirement_extractor import extract_requirements
from src.validator import AnalysisError, validate_inquiry


@dataclass
class AnalysisResult:
    inquiry: str
    created_at: str
    classification: dict
    requirements: dict
    complexity: dict
    blueprint: dict
    llm_mode: str
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "inquiry": self.inquiry, "created_at": self.created_at,
            "classification": self.classification, "requirements": self.requirements,
            "complexity": self.complexity, "blueprint": self.blueprint,
            "llm_mode": self.llm_mode, "warnings": list(self.warnings),
        }


class InquiryAnalyzer:
    def __init__(self, classifier: Optional[InquiryClassifier] = None, llm: Optional[LLMClient] = None):
        self.classifier = classifier or InquiryClassifier.load()
        self.llm = llm or LLMClient()
        self._offline = LLMClient(mode="mock")

    def analyze(self, inquiry: str) -> AnalysisResult:
        text = validate_inquiry(inquiry)  # raises InquiryValidationError
        warnings: List[str] = []
        classification = self.classifier.predict(text)
        if classification["is_uncertain"]:
            warnings.append(
                f"Category confidence is low ({classification['confidence']:.0%}, threshold "
                f"{classification['threshold']:.0%}); treat the category as a guess and confirm scope.")

        active, mode = self.llm, self.llm.mode
        try:
            reqs = extract_requirements(text, classification, active)
        except (LLMError, AnalysisError) as exc:
            if not active.is_live:
                raise
            warnings.append(f"Live LLM unavailable for requirement extraction ({exc}); "
                            "used the offline engine instead.")
            active, mode = self._offline, "mock (fallback)"
            reqs = extract_requirements(text, classification, active)

        complexity = estimate_complexity(reqs.model_dump(), text, classification).to_dict()

        try:
            blueprint = generate_blueprint(text, reqs, classification, complexity, active)
        except (LLMError, AnalysisError) as exc:
            if not active.is_live:
                raise
            warnings.append(f"Live LLM unavailable for blueprint generation ({exc}); "
                            "used the offline engine instead.")
            mode = "mixed (live + offline fallback)"
            blueprint = generate_blueprint(text, reqs, classification, complexity, self._offline)

        return AnalysisResult(
            inquiry=text, created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            classification=classification, requirements=reqs.model_dump(), complexity=complexity,
            blueprint=blueprint.model_dump(), llm_mode=mode, warnings=warnings)
