# Architecture

## Pipeline

```mermaid
flowchart TD
    A[Client inquiry] --> B[Streamlit UI]
    B --> V[Input validation]
    V --> C[Preprocessing]
    C --> D[TF-IDF + Logistic Regression]
    D --> E{Confidence >= 0.45?}
    E -- yes --> F[Category + optional secondary]
    E -- no --> G[Label: Uncertain + warning]
    F --> H[LLM requirement extractor]
    G --> H
    H --> I[Pydantic validation + retry]
    I --> J[Complexity and urgency rules]
    J --> K[LLM blueprint generator]
    K --> L[Pydantic validation + retry]
    L --> M[(SQLite history)]
    L --> N[Dashboard]
    N --> O[Markdown / PDF export]
    H -. API failure .-> X[Offline engine fallback]
    K -. API failure .-> X
```

## Components

| Module | Responsibility |
|---|---|
| `src/preprocessing.py` | Lower-casing, URL/email removal, normalisation (`e-commerce` -> `ecommerce`), deterministic stratified 80/20 split (seed 42) |
| `src/classifier.py` | sklearn `Pipeline(TfidfVectorizer, LogisticRegression)`; applies confidence policy; auto-retrains if the pickle cannot be loaded |
| `src/requirement_extractor.py` | Prompt + schema for extracting requirements; classifier uncertainty is passed to the LLM |
| `src/complexity_estimator.py` | Rule-based points system and urgency parsing |
| `src/blueprint_generator.py` | Prompt grounded in the validated requirements, category and complexity |
| `src/validator.py` | Pydantic schemas, input checks, JSON extraction, validate-and-retry |
| `src/llm_client.py` / `src/mock_llm.py` | Provider access and the offline engine |
| `src/inquiry_analyzer.py` | Orchestration and graceful degradation |
| `utils/storage.py` | SQLite persistence for the Overview tab |
| `utils/report_exporter.py` | Markdown and PDF generation |

## Confidence policy
- `top probability < 0.45` -> category `Uncertain`, UI warning, and the LLM is told not to assume a category.
- `second probability >= 0.25` (and not uncertain) -> shown as a secondary category, e.g. `Web Development / Automation`.
- Single-label model, so "hybrid" labels come from the top-2 probabilities, not multi-label training.
- Both thresholds are untuned defaults (see `docs/Technical_Approach_Report.md` for how they behave).

## Complexity rules (rule-based, not ML)
| Rule | Points |
|---|---|
| Functional requirements: 3-4 / 5-7 / 8+ | +1 / +2 / +3 |
| Integrations: 1 / 2 / 3+ | +1 / +2 / +3 |
| AI/ML components: 1 / 2+ | +2 / +3 |
| AI requested but data availability unknown | +1 |
| Real-time / live data / GPS | +1 |
| Compliance or regulated data | +2 |
| Web + mobile both required | +1 |
| Scale indicators (enterprise, multi-branch, thousands+...) | +1 |
| 5+ missing-information items | +1 |

Maximum 16. **Low** 0-3, **Medium** 4-7, **High** 8+. A separate *uncertainty* rating (Low/Medium/High)
reflects how many details are missing or whether the classification was uncertain.
Urgency is parsed from the timeline: <=4 weeks or ASAP = High, <=~3 months = Medium, longer = Low, none = Unspecified.

## LLM reliability
1. Prompts demand a single JSON object matching a stated schema; instructions forbid inventing facts.
2. Responses are stripped of code fences, nulls are dropped, then validated with Pydantic.
3. On failure the validation error is appended to the prompt and the call is retried (up to 2 retries).
4. If the live API fails or retries are exhausted, that stage falls back to the offline engine and a warning is recorded in the result.
5. Offline mode returns the same JSON shape and passes through the same validation, so tests exercise the real path.

## Configuration
See `.env.example`. `CYNBIT_LLM_MODE` = `auto` | `live` | `mock`.
