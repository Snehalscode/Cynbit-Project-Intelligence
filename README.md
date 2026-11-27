# Cynbit Project Intelligence

An AI-powered client-inquiry analysis and project-discovery platform. It turns an unstructured
client message into a structured discovery document: project category, requirements, missing
information, complexity, urgency, a preliminary technical blueprint and a downloadable report.

**Hybrid architecture:** a trained scikit-learn classifier handles the measurable task (project
category); an LLM handles language understanding (requirements, gaps, blueprint). LLM output is
validated with Pydantic, retried on failure, and falls back to an offline engine if the API is down.

> **Honest status:** the classifier is trained on **synthetic** data and is **not production-ready**.
> See [Model performance](#model-performance) for real, separately-measured numbers.

## Quick start

```bash
git clone <your-repo-url> && cd Cynbit-Project-Intelligence
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                     # optional: add ANTHROPIC_API_KEY
streamlit run app.py
```

The trained model is committed, so the app works immediately. If the saved model is incompatible
with your scikit-learn version it is automatically retrained from `data/raw/inquiries.csv` (seconds).

### LLM modes
| Mode | When | Behaviour |
|---|---|---|
| Live | `ANTHROPIC_API_KEY` set | Claude extracts requirements and writes the blueprint |
| Offline | no key (or `CYNBIT_LLM_MODE=mock`) | Deterministic heuristic engine; works with no network, but is **shallower** than the real LLM |
| Fallback | live call fails or returns invalid JSON 3 times | Falls back to offline for that stage; a warning is shown in the UI |

## Reproduce the model

```bash
python data/generate_synthetic.py      # writes data/raw/inquiries.csv (960 synthetic rows, seed 42)
python training/train_model.py         # cleans, splits, cross-validates, trains, saves models/
python training/evaluate_model.py      # writes evaluation/metrics.json + confusion_matrix.png
pytest                                 # 26 tests, fully offline
```

## Model performance

| Evaluation set | n | Accuracy | Macro-F1 |
|---|---|---|---|
| Synthetic held-out split (same templates as training, **optimistic**) | 192 | 87.0% | 0.869 |
| Hand-written messy inquiries (never used for training or tuning) | 60 | 85.0% | 0.856 |

5-fold CV macro-F1 on the training portion: ~0.87 +/- 0.03.

Things to know before trusting these numbers:
- The hand-written set is small (60), so the true accuracy could plausibly be 10+ points either way.
  It was written by the project author, not collected from real clients. Replace or extend it with
  real inquiries as soon as you have them.
- `Web Development` acts as a catch-all (64% precision on the hand-written set).
- The **confidence rule** labels an inquiry `Uncertain` when the top probability is below 0.45. On
  the hand-written set it flags 17 of 60; the 43 confident predictions are 90.7% accurate. The
  threshold is an untuned default and is conservative there (71% of flagged inquiries were right).

## Project structure

```
app.py                      Streamlit UI (6 sections)
src/
  preprocessing.py          text cleaning, dataset loading, deterministic split
  classifier.py             TF-IDF + Logistic Regression, confidence policy
  inquiry_analyzer.py       pipeline orchestrator + fallback logic
  requirement_extractor.py  LLM stage 1 (prompt + schema)
  blueprint_generator.py    LLM stage 2 (prompt + schema)
  complexity_estimator.py   rule-based complexity / urgency (not ML)
  validator.py              Pydantic schemas, input validation, validate-and-retry loop
  llm_client.py             Anthropic client + mode selection
  mock_llm.py               offline heuristic engine
data/generate_synthetic.py  reproducible dataset generator
data/raw/                   inquiries.csv (synthetic), handwritten_test.csv
data/processed/             cleaned_inquiries.csv (+ local SQLite history, git-ignored)
models/                     inquiry_classifier.pkl (full sklearn Pipeline), tfidf_vectorizer.pkl
training/                   train_model.py, evaluate_model.py
evaluation/                 metrics.json, confusion_matrix.png
utils/                      report_exporter.py (Markdown + PDF), storage.py (SQLite), helpers.py
tests/                      classifier, validator, analyzer/estimator/storage/export tests
docs/                       AI_Opportunity_Report.md, Technical_Approach_Report.md, Architecture.md
```

Additions beyond the original proposal (each fixes a gap that would otherwise break a claimed feature):
`data/generate_synthetic.py` (reproducible data), `data/raw/handwritten_test.csv` (honest evaluation),
`src/llm_client.py` + `src/mock_llm.py` (provider + offline mode), `utils/storage.py` (Overview tab needs
history), `pytest.ini`. `inquiry_classifier.pkl` stores the whole TF-IDF + classifier pipeline, so the two
files can never drift apart; `tfidf_vectorizer.pkl` is a copy of the fitted vectorizer for inspection.

## Deploying to Streamlit Community Cloud
1. Push to GitHub, create an app pointing at `app.py`.
2. (Optional) In *Settings > Secrets* add `ANTHROPIC_API_KEY = "..."`. Without it the demo runs offline.
3. The analysis history DB is ephemeral on Streamlit Cloud; the Overview tab resets on restart.

## Limitations
- Synthetic training data; small hand-written evaluation set; English only.
- Complexity scores and roadmap durations are heuristics for a first conversation, not estimates to quote.
- The offline engine extracts less than the live LLM and misses inquiries without clear verbs or keywords.
- Not tested against real client data or at scale. Do not send confidential inquiries to the live LLM
  unless your agreement with the provider allows it.
