# Technical Approach Report

## 1. Overview
A seven-stage pipeline: input -> preprocessing -> ML classification -> LLM requirement
analysis -> rule-based complexity -> LLM blueprint -> dashboard/report. See `Architecture.md`
for the diagram and rules.

## 2. Dataset
**Source:** synthetic, produced by `data/generate_synthetic.py` (seed 42, reproducible).
960 unique inquiries, 160 per class: AI/ML, Web Development, Mobile Development, Cloud/DevOps,
Automation, Data Analytics.

**Design choices to avoid a trivially separable dataset**
- 24 business domains and 12 slot pools combined with 14-20 need templates per class.
- 10 opening styles, optional budget/timeline/user-count sentences, 25% lower-cased text.
- 15% short, vague inquiries.
- 30% contain a *secondary need from another category* ("Later we may also want ..."); the label
  remains the primary need.
- Vocabulary is shared across classes (dashboard, data, users, automate, app, cloud).
- Duplicates removed.

**Known weaknesses:** template structure repeats, so a random split leaks style between train and
test and overstates accuracy. Real inquiries are longer, messier, multilingual and often multi-topic.

**Hand-written evaluation set:** `data/raw/handwritten_test.csv`, 60 inquiries (10 per class)
written to resemble real messages (typos, vague wording, mixed domains, pain-point phrasing).
Never used for training or tuning. It was written by the project author, so it is *more* realistic
than the synthetic split but not independent of the author's assumptions.

## 3. Preprocessing
`src/preprocessing.py`: lower-case, remove URLs/emails, normalise a few tokens (`e-commerce`,
`ci/cd`, `on-prem`), strip punctuation, collapse whitespace. Stop words, uni+bigram extraction and
sublinear TF scaling are handled inside the `TfidfVectorizer`. The same function runs at training and
inference time. A deterministic stratified 80/20 split (seed 42) is shared by training and evaluation.

## 4. Model selection
`Pipeline(TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, stop_words="english", min_df=2),
LogisticRegression(C=10, max_iter=2000))`.

Why this model: small data, sparse text features, need for calibrated-ish probabilities for the
confidence rule, fast training, and coefficients that can be inspected. No hyperparameter search
was run; `C=10` was chosen so probabilities are not overly flat across six classes. The
pipeline is serialised as one object so the vectorizer and classifier cannot diverge.

## 5. Evaluation
| Set | n | Accuracy | Macro-P | Macro-R | Macro-F1 |
|---|---|---|---|---|---|
| Synthetic held-out (optimistic) | 192 | 0.870 | 0.872 | 0.870 | 0.869 |
| Hand-written (honest, small) | 60 | 0.850 | 0.874 | 0.850 | 0.856 |

5-fold stratified CV on the training portion: macro-F1 ~0.87 +/- 0.03.

Per-class F1 on the hand-written set: AI/ML 0.80, Web 0.75, Mobile 0.95, Cloud/DevOps 0.89,
Automation 0.80, Data Analytics 0.95. Web Development is the main sink class (precision 0.64):
ambiguous inquiries drift to it. Full per-class numbers and confusion matrices are in
`evaluation/metrics.json` and `evaluation/confusion_matrix.png`.

**Confidence policy** (threshold 0.45): on the hand-written set 17/60 are flagged Uncertain; the 43
confident predictions are 90.7% accurate; the 17 flagged ones were still 70.6% correct, so the
threshold is conservative and could be lowered with more data. It was *not* tuned on the evaluation
sets; a proper calibration needs a separate validation set of real inquiries.

**Statistical caution:** with n=60 a 95% interval around 85% accuracy is roughly +/-9 points.
Differences between this model and alternatives smaller than that cannot be distinguished.

## 6. LLM stages and prompt engineering
- **System prompt per stage** defining role, rules and the output contract.
- **Anti-hallucination rules:** use only stated/implied information; `null` for unknown
  budget/timeline; missing-information items must be concrete.
- **Schema in the prompt** and **Pydantic validation** on the response (`ExtractedRequirements`,
  `Blueprint`).
- **Retry with feedback:** the validation error is appended to the prompt (max 2 retries).
- **Grounding:** the blueprint prompt receives the original inquiry, category and confidence,
  complexity score and the validated requirements JSON, and is told AI/ML may only be recommended if
  `ai_opportunities` is non-empty.
- **Uncertainty propagation:** if classification is `Uncertain`, the extraction prompt tells the model
  not to assume a category.
- **Graceful degradation:** API failure or exhausted retries triggers the offline engine, recorded in
  `warnings` and `llm_mode`.

## 7. Complexity and urgency
Rule-based points system (documented in `Architecture.md`), explicitly *not* ML. The rules and
thresholds are author-chosen heuristics; they have not been validated against actual project outcomes.

## 8. Testing
26 offline tests (`pytest`): classifier behaviour (known inputs, threshold logic, uncertain case),
validator (fences, nulls, retry, give-up), analyzer end-to-end with the offline engine, fallback
on simulated API outage, complexity/urgency rules, SQLite round-trip, Markdown/PDF export. The live
LLM path is **not** covered by automated tests (it requires an API key and network); it shares the
validation code that is tested.

## 9. Execution plan
1. Generate data -> train -> evaluate (`data/`, `training/`).
2. Run the app locally, try the five built-in examples.
3. Add an API key to test the live path on a handful of real inquiries.
4. Log real inquiries, label them, and retrain; compare on a held-out real set.
5. Deploy to Streamlit Community Cloud.

## 10. Limitations and next steps
- Synthetic training data; replace with labelled real inquiries.
- Single-label model; true multi-label (OneVsRest) is a next step if hybrid projects are common.
- English only.
- Offline engine is keyword-based and less capable than the live LLM.
- No authentication or multi-user isolation; history is a local SQLite file.
- Live-LLM output quality has not been systematically evaluated.
