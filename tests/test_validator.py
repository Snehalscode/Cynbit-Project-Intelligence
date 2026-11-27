import json

from src.validator import (AnalysisError, ExtractedRequirements, InquiryValidationError, MAX_RETRIES,
                           extract_json_text, parse_and_validate, validate_inquiry, validated_llm_call)

VALID = {"summary": "s", "business_domain": "Logistics", "functional_requirements": ["a"],
         "timeline": None, "goals": None}


class FakeLLM:
    """Returns queued responses and records the prompts it received."""
    def __init__(self, responses):
        self.responses, self.prompts = list(responses), []

    def generate(self, task, system, user, context=None):
        self.prompts.append(user)
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


def raises(exc, fn, *a):
    try:
        fn(*a)
    except exc:
        return True
    raise AssertionError(f"{exc.__name__} not raised")


def test_validate_inquiry_rules():
    assert validate_inquiry("  A web app for my shop please  ") == "A web app for my shop please"
    raises(InquiryValidationError, validate_inquiry, "")
    raises(InquiryValidationError, validate_inquiry, None)
    raises(InquiryValidationError, validate_inquiry, "too short")
    raises(InquiryValidationError, validate_inquiry, "x" * 6000)
    raises(InquiryValidationError, validate_inquiry, "1234567890 !!!! ???? 1234")


def test_extract_json_handles_fences_and_chatter():
    assert json.loads(extract_json_text('```json\n{"a": 1}\n```')) == {"a": 1}
    assert json.loads(extract_json_text('Sure! Here you go: {"a": {"b": 2}} Hope it helps')) == {"a": {"b": 2}}
    raises(ValueError, extract_json_text, "no json here")


def test_parse_valid_drops_nulls_and_applies_defaults():
    m = parse_and_validate(json.dumps(VALID), ExtractedRequirements)
    assert m.goals == [] and m.timeline is None and m.missing_information == []


def test_missing_required_field_fails():
    raises(Exception, parse_and_validate, json.dumps({"summary": "only"}), ExtractedRequirements)


def test_retry_recovers_and_includes_error_in_prompt():
    llm = FakeLLM(["this is not json", json.dumps(VALID)])
    m = validated_llm_call(llm, "requirements", "sys", "user prompt", {}, ExtractedRequirements)
    assert m.business_domain == "Logistics"
    assert len(llm.prompts) == 2
    assert "INVALID" in llm.prompts[1] and "user prompt" in llm.prompts[1]


def test_gives_up_after_max_retries():
    llm = FakeLLM(["{not valid"])
    raises(AnalysisError, validated_llm_call, llm, "requirements", "s", "u", {}, ExtractedRequirements)
    assert len(llm.prompts) == MAX_RETRIES + 1


def test_schema_violation_triggers_retry():
    bad = json.dumps({"summary": "s"})  # missing business_domain
    llm = FakeLLM([bad, json.dumps(VALID)])
    validated_llm_call(llm, "requirements", "s", "u", {}, ExtractedRequirements)
    assert len(llm.prompts) == 2
