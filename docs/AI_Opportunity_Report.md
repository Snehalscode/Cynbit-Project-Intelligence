# AI Opportunity Report: Cynbit Project Intelligence

## 1. Context
Technology and software-services companies depend on a steady stream of inbound client inquiries
(web forms, emails, calls, chat). The first conversation sets the tone for the whole engagement,
yet the inquiries themselves are usually unstructured: clients describe a pain point ("our
deliveries are always late") rather than a specification, and rarely state budget, timeline,
scale, integrations or data availability.

## 2. The problem
- **Slow triage:** a senior person must read each inquiry, decide what kind of project it is,
  and who should handle it.
- **Inconsistent discovery:** the questions asked depend on who reads the inquiry, so gaps are
  found late (after estimates are given).
- **Weak first estimates:** without structured requirements, early scope, risk and effort
  guesses are inconsistent and hard to compare between inquiries.
- **Lost context:** the reasoning behind a first estimate is rarely recorded in a reusable form.

## 3. Why AI is a good fit (and where it is not)
| Task | Approach | Why |
|---|---|---|
| Route inquiry to a project category | Supervised ML (TF-IDF + Logistic Regression) | Fixed label set; measurable with precision/recall; cheap, fast, explainable |
| Extract requirements, constraints, missing info | LLM | Open-ended language understanding; no fixed schema in the input |
| Draft a technical blueprint and risks | LLM grounded in extracted requirements | Needs synthesis and domain knowledge |
| Score complexity and urgency | Transparent rules | Must be auditable and debatable by humans; ML would add opacity without training data |

Using each technique where it is strongest keeps the system testable and explainable, and avoids
sending a task to an expensive LLM when a small classifier can do it.

## 4. Use cases for Cynbit
1. **Inquiry triage:** classify and prioritise inbound leads, with an explicit "Uncertain" label
   when the system is not sure, so humans handle ambiguous cases.
2. **Discovery preparation:** auto-generate the list of clarifying questions before the first
   client call.
3. **Preliminary scoping:** give sales and delivery leads a shared, structured first view of
   scope, integrations, AI opportunities and risks.
4. **Proposal acceleration:** reuse the blueprint and roadmap as a starting point for the
   proposal, edited by an engineer.
5. **Pipeline analytics:** because every analysis is stored, the team can see which categories
   and complexity levels dominate demand.

## 5. Why this opportunity
- **Low risk, high leverage:** outputs are drafts reviewed by a person; a wrong suggestion
  costs minutes, not a client.
- **Measurable:** the classifier can be evaluated objectively and improved with real data.
- **Demonstrates capability:** the product shows the same ML + LLM engineering Cynbit would
  offer to clients (structured LLM output, validation, evaluation, fallbacks).
- **Incremental path:** real inquiries logged by the tool become the training data that
  replaces the synthetic set.

## 6. Risks and how the design addresses them
| Risk | Mitigation in the system |
|---|---|
| LLM invents details (budgets, tools) | Prompts forbid invention; unknown budget/timeline stay `null`; missing info is listed explicitly |
| Over-trust in estimates | Complexity labelled "preliminary" with a separate uncertainty rating; disclaimer on every report |
| Misclassification | Confidence threshold, "Uncertain" label, top-2 categories |
| Malformed LLM output | Pydantic validation, retry with error feedback, offline fallback |
| Provider outage / cost | Offline engine keeps the app usable; classifier runs locally |
| Confidential client data sent to a third-party API | Documented in the README; offline mode available; recommend a data-processing agreement before live use |
| Synthetic training data | Disclosed everywhere; separate hand-written test set; plan to retrain on real inquiries |

## 7. Success measures for a real pilot
- Classifier macro-F1 on **real** inquiries (target to be set after a baseline measurement).
- Share of inquiries flagged `Uncertain` and how often humans agree with the flag.
- Minutes saved in first-pass triage per inquiry (measure before/after, not assumed).
- Number of key facts (budget, timeline, integrations) the analysis surfaced that were later
  confirmed by the client.

## 8. Limitations of this deliverable
The prototype has been evaluated only on synthetic and author-written data. No claims about
real-world accuracy or time savings are made; those require a pilot with real inquiries.
