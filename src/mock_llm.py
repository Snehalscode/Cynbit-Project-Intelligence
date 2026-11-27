"""Offline heuristic engine that stands in for the LLM when no API key is available
(demo fallback, CI, unit tests). It reads the inquiry with regex/keyword rules and returns
JSON text in exactly the shape the live LLM must produce, so the same Pydantic validation
path is exercised. It is deliberately simpler than the real LLM: expect shallower extraction.
"""
from __future__ import annotations

import json
import re
from typing import List

VERBS = {
    "track", "monitor", "predict", "notify", "send", "manage", "book", "schedule", "generate",
    "create", "view", "see", "download", "upload", "pay", "search", "log", "sign", "report",
    "analyse", "analyze", "automate", "sync", "detect", "classify", "scan", "approve", "order",
    "reserve", "display", "visualize", "visualise", "store", "import", "export", "integrate",
    "alert", "forecast", "recommend", "extract", "calculate", "share", "compare", "filter",
    "update", "reschedule", "submit", "access", "check", "measure", "handle", "process",
    "collect", "list", "browse", "raise", "estimate", "flag", "transcribe", "read", "suggest",
    "navigate", "mark", "fill", "take", "connect", "log", "add", "edit", "delete", "review",
}
_VERB_ALT = "|".join(sorted(VERBS, key=len, reverse=True))
_TRIGGER = re.compile(
    rf"(?:\bto|\bcan|\bshould|\bmust|\bwill|\bwhere\s+\w+(?:\s+can)?|\bso\s+\w+\s+can|\bthat|\bwhich)\s+((?:{_VERB_ALT})\b.*)",
    re.IGNORECASE)
_CUT = re.compile(r"\s+(?:so that|because|which will|in order to|with a budget|within|by the end)\b.*", re.I)

DOMAINS = {
    "Logistics": r"logistic|delivery|fleet|shipment|warehouse|courier|freight|vehicle|rider",
    "Retail / E-commerce": r"retail|store|shop|ecommerce|e-commerce|candle|fashion|merchant|pos\b",
    "Healthcare": r"hospital|clinic|patient|doctor|medical|health|pharmacy",
    "Education": r"school|student|course|learning|university|tutor|teacher|class\b|kids",
    "Finance / Insurance": r"bank|loan|fintech|insurance|claims?|accounting|tax|invoice|payments?",
    "Real Estate / Construction": r"real estate|property|tenant|construction|landlord",
    "Hospitality / Food": r"restaurant|hotel|cafe|food|menu|catering|reservation",
    "Manufacturing": r"factory|plant|machine|production|manufactur|sensor",
    "Agriculture": r"farm|crop|agri|harvest",
    "HR / Recruitment": r"\bhr\b|recruit|employee|payroll|onboarding|resume|job board",
    "Travel": r"travel|tour|flight|booking agency",
    "Legal": r"law firm|legal|contract|lawyer",
    "Media / Marketing": r"media|marketing|campaign|ads\b|advert|content",
    "Fitness / Wellness": r"gym|yoga|fitness|wellness|membership",
    "Telecom / IT services": r"telecom|saas|software company|isp\b",
}

AI_SIGNAL = re.compile(
    r"predict|machine learning|\bml\b|\bai\b|artificial intelligence|neural|detect|recommend|chatbot|"
    r"chat bot|\bllm\b|gpt|computer vision|\bnlp\b|classif|forecast|sentiment|anomal|fraud|"
    r"smart system|image recognition|\bocr\b|transcri|summaris", re.I)

# (trigger, functional requirement if not already stated, integration, non-functional, compliance, missing-info)
CATALOG = [
    dict(t=r"\bgps\b|telematics|fleet|vehicle tracking|track\w* (?:the )?(?:delivery )?(?:vehicles|drivers|riders|trucks)",
         func="Real-time vehicle location tracking", integ="GPS / telematics tracking API",
         nf="Near real-time location updates",
         miss="Fleet size, tracking hardware and location update frequency"),
    dict(t=r"\bmaps?\b|\broutes?\b|navigat|geolocation", integ="Maps / geolocation API"),
    dict(t=r"notif|alert|\bsms\b|push notification|reminder|notify|follow[- ]?up e-?mail|welcome e-?mail",
         integ="Notification services (email / SMS / push)"),
    dict(t=r"whatsapp", integ="WhatsApp Business API"),
    dict(t=r"payment|checkout|billing|subscription|pay by|pay online|\bpay\b",
         func="Online payments and billing", integ="Payment gateway (e.g. Stripe / Razorpay)",
         comp="Payment card data security (PCI DSS)"),
    dict(t=r"\bcrm\b|salesforce|hubspot|zoho", integ="CRM system"),
    dict(t=r"\berp\b|\bsap\b|tally|odoo|quickbooks", integ="ERP / accounting system"),
    dict(t=r"shopify|woocommerce|magento", integ="E-commerce platform API"),
    dict(t=r"\bslack\b|microsoft teams", integ="Slack / Teams messaging"),
    dict(t=r"e-?signature|docusign", integ="E-signature service"),
    dict(t=r"legacy|existing (?:system|software|erp|database)|current (?:system|software)",
         integ="Existing / legacy systems"),
    dict(t=r"log in|login|sign in|user account|\broles?\b|authentication|membership|portal|accounts",
         func="User authentication and role-based access"),
    dict(t=r"dashboard|reports?\b|\bkpi|analytics", func="Reporting and dashboards"),
    dict(t=r"\badmin|back ?office", func="Admin panel for managing data and content"),
    dict(t=r"ecommerce|e-commerce|online store|shopping cart|catalogue|catalog",
         func="Product catalogue, cart and checkout"),
    dict(t=r"booking|appointment|reservation|\breserve|schedul", func="Booking and scheduling"),
    dict(t=r"inventory|stock", func="Inventory tracking"),
    dict(t=r"\bsearch\b", func="Search functionality"),
    dict(t=r"landing page|company website|marketing site|\bwebsite\b|\bblog\b", func="Public website pages and content management"),
    dict(t=r"sign-?up|contact form|\bforms?\b", func="Form capture (sign-up / contact / enquiry)"),
    dict(t=r"pricing|price list", func="Pricing / plans presentation"),
    dict(t=r"upload|\bcsv\b", func="Bulk data import (CSV / Excel upload)"),
    dict(t=r"real-?time|instant|live (?:data|updates?|tracking|feed|location)", nf="Real-time data processing"),
    dict(t=r"offline|poor (?:network|internet)|bad internet|low connectivity",
         nf="Offline-first operation with later sync"),
    dict(t=r"hindi|arabic|multi-?language|multilingual|languages", nf="Multi-language support"),
    dict(t=r"secure|security", nf="Strong security practices"),
    dict(t=r"scal|thousands|millions|traffic spike|autoscal|auto scal|high availability|failover",
         nf="Scalability and high availability"),
    dict(t=r"\bseo\b", nf="SEO-friendly implementation"),
    dict(t=r"responsive|mobile friendly|looks terrible on phones", nf="Responsive across devices"),
    dict(t=r"patient|hospital|clinic|medical|health", comp="Health data privacy (HIPAA / local equivalents)"),
    dict(t=r"\bbank|\bloan|\bkyc\b|insurance|financial|fintech", comp="Financial regulation and KYC/AML obligations"),
    dict(t=r"gdpr|personal data|privacy|children|\bkids\b", comp="Personal-data protection (consent, retention)"),
    dict(t=r"compliance|auditor|\baudit", comp="Audit and regulatory evidence requirements"),
]

AI_CATALOG = [
    (r"delay|\beta\b|arrival time", "ETA and delay prediction"),
    (r"demand|forecast|sales prediction|stock-?outs?", "Demand / time-series forecasting"),
    (r"churn|cancel|attrition|about to leave", "Churn / attrition prediction"),
    (r"recommend|suggestions? based on|what goes with", "Recommendation engine"),
    (r"chatbot|chat bot|assistant|conversational|\bllm\b|gpt|q&a|question answering|suggest repl", "Conversational AI / LLM assistant"),
    (r"image|vision|photo|camera|cctv|video|defect|\bocr\b|scanned", "Computer vision / image analysis"),
    (r"fraud|anomal|fake", "Anomaly / fraud detection"),
    (r"sentiment|\bnlp\b|document|contract|transcri|speech|voice|summaris|read(?:s)? .*(?:email|document)", "NLP / document understanding"),
    (r"failure|break ?down|maintenance", "Predictive maintenance"),
]

MODEL_FOR = {
    "ETA and delay prediction": "Gradient boosting (LightGBM/XGBoost) on trip history, traffic and weather features",
    "Demand / time-series forecasting": "Time-series forecasting (Prophet or LightGBM with lag features)",
    "Churn / attrition prediction": "Gradient boosting classifier with logistic-regression baseline",
    "Recommendation engine": "Hybrid recommender (collaborative filtering + content-based)",
    "Conversational AI / LLM assistant": "LLM API with retrieval-augmented generation (RAG) over client documents",
    "Computer vision / image analysis": "Transfer-learning CNN (EfficientNet/ResNet) fine-tuned on labelled images",
    "Anomaly / fraud detection": "Isolation Forest / gradient boosting combined with a rule engine",
    "NLP / document understanding": "Transformer-based text classification/extraction or LLM extraction",
    "Predictive maintenance": "Gradient boosting / survival model on sensor time-series",
    "Predictive modelling": "Supervised model (gradient boosting baseline) chosen after data review",
}

BUDGET_RE = re.compile(
    r"(?:budget|cost|spend|afford)[^.\n]{0,40}?((?:[$₹€£]|inr|usd|rs\.?)\s?[\d,\.]+\s?(?:k|m|lakh|lakhs|crore)?|[\d,\.]+\s?(?:k|lakh|lakhs|usd|inr|dollars|rupees|eur)\b)"
    r"|((?:[$₹€£])\s?[\d,\.]+\s?(?:k|m|lakh|lakhs)?)", re.I)
TIMELINE_RE = re.compile(
    r"((?:within|in|by|over|under|before)?\s*\d+\s*(?:-\s*\d+\s*)?(?:days?|weeks?|months?)\b|asap|urgent(?:ly)?|immediately|"
    r"next (?:week|month|quarter)|end of (?:the )?(?:month|quarter|year))", re.I)


def _find(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.I) is not None


def _dedupe(items: List[str]) -> List[str]:
    seen, out = set(), []
    for i in items:
        k = i.lower()
        if k not in seen:
            seen.add(k)
            out.append(i)
    return out


def _clauses(text: str) -> List[str]:
    clauses: List[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        m = _TRIGGER.search(sentence)
        if not m:
            continue
        seg = _CUT.sub("", m.group(1)).strip(" .!?")
        parts = re.split(r",\s*(?:and\s+)?|\s+and\s+|;", seg)
        current: List[str] = []
        for p in parts:
            p = p.strip()
            if not p:
                continue
            first = p.split()[0].lower()
            if first in VERBS or not current:
                current.append(p)
            else:
                current[-1] += " and " + p
        for c in current:
            words = c.split()
            if 2 <= len(words) <= 14:
                clauses.append(c[0].upper() + c[1:])
    return _dedupe(clauses)[:8]


class MockLLM:
    def generate(self, task: str, context: dict) -> str:
        if task == "requirements":
            return json.dumps(self._requirements(context.get("inquiry", ""), context.get("classification", {})))
        if task == "blueprint":
            return json.dumps(self._blueprint(context))
        raise ValueError(f"Unknown task: {task}")

    # ------------------------------------------------------------------ requirements
    def _requirements(self, text: str, classification: dict) -> dict:
        low = text.lower()
        top_cat = classification.get("top_category", "")
        ai_gate = bool(AI_SIGNAL.search(text)) or top_cat == "AI/ML"

        # domain
        scores = {d: len(re.findall(p, low)) for d, p in DOMAINS.items()}
        domain, best = max(scores.items(), key=lambda kv: kv[1])
        if best == 0:
            domain = "General / not specified"

        functional = _clauses(text)
        clause_blob = " ".join(functional).lower()
        integrations, nonfunc, compliance, missing_hits = [], [], [], []
        for e in CATALOG:
            if not _find(e["t"], low):
                continue
            if e.get("func") and not _find(e["t"], clause_blob):
                functional.append(e["func"])
            if e.get("integ"):
                integrations.append(e["integ"])
            if e.get("nf"):
                nonfunc.append(e["nf"])
            if e.get("comp"):
                compliance.append(e["comp"])
            if e.get("miss"):
                missing_hits.append(e["miss"])

        ai_items: List[str] = []
        if ai_gate:
            for pat, label in AI_CATALOG:
                if _find(pat, low):
                    ai_items.append(label)
            if not ai_items and re.search(r"predict|forecast", low):
                ai_items.append("Predictive modelling")
            if not ai_items:
                ai_items.append("AI/ML capability (scope to be defined)")
        # keep the AI list focused
        ai_items = _dedupe(ai_items)[:3]
        if ai_items and not AI_SIGNAL.search(" ".join(functional)):
            for a in ai_items:
                if len(functional) < 8:
                    functional.append(f"AI capability: {a}")

        # platforms
        platforms = []
        if _find(r"\b(android|ios|iphone|mobile app|mobile application|flutter|react native|play store|app store|phones?)\b", low):
            platforms.append("mobile")
        if _find(r"\b(web|website|portal|browser|saas|dashboard|landing page|online store|admin panel|site)\b", low):
            platforms.append("web")
        if not platforms:
            platforms = ["mobile"] if top_cat == "Mobile Development" else ["web"] if top_cat in ("Web Development", "") else []

        timeline_m = TIMELINE_RE.search(text)
        timeline = timeline_m.group(1).strip() if timeline_m else None
        budget_m = BUDGET_RE.search(text)
        budget = (budget_m.group(1) or budget_m.group(2)).strip() if budget_m else None

        constraints = []
        if budget:
            constraints.append(f"Budget: {budget}")
        if timeline:
            constraints.append(f"Timeline: {timeline}")
        if _find(r"non-?technical|small team", low):
            constraints.append("Client team is small / non-technical; handover and training needed")
        if _find(r"cheap phones|poor (network|internet)|bad internet", low):
            constraints.append("Low-end devices and unreliable connectivity")
        if "Existing / legacy systems" in integrations:
            constraints.append("Must coexist with existing systems")

        goals = []
        for s in re.split(r"(?<=[.!?])\s+", text):
            m = re.search(r"\b((?:reduce|increase|improve|save|automate|streamline|cut|grow|boost|eliminate|stop|avoid)\b[^.!?]{3,90})", s, re.I)
            if m:
                goals.append(m.group(1).strip(" ,"))
        if not goals:
            goals.append(f"Deliver a working solution for the {domain.lower()} business need described")
        goals = _dedupe(goals)[:3]

        # missing information
        missing = []
        if not budget:
            missing.append("Budget range or funding constraints")
        if not timeline:
            missing.append("Target launch date or delivery timeline")
        if not _find(r"\b\d[\d,]*\s*(?:\+\s*)?(?:users|customers|stores|branches|locations|employees|vehicles|members|orders|emails|patients|students|sites|machines)\b|\bthousand|\bmillion", low):
            missing.append("Expected number of users, locations or transaction volume")
        if not platforms:
            missing.append("Target platforms (web, iOS, Android) and device support")
        if not _find(r"existing|current|legacy|already|currently", low):
            missing.append("Existing systems or tools to integrate with or replace")
        if ai_items and not _find(r"\bdata\b|dataset|records|history|logs|historical|photos|recordings|emails|documents", low):
            missing.append("Availability, volume and quality of historical data for AI/ML")
        if compliance:
            missing.append("Specific regulatory obligations and data-residency requirements")
        if not _find(r"aws|azure|gcp|google cloud|cloud|on-?prem|server", low):
            missing.append("Hosting / deployment preference (cloud provider or on-premise)")
        if not _find(r"customers|staff|admin|users|employees|managers|team|students|patients|drivers|riders|clients|members|tutors|reps", low):
            missing.append("Primary user roles and permissions")
        if not _find(r"reduce|increase|improve|save|%|kpi|goal|metric", low):
            missing.append("Success metrics / KPIs for the project")
        missing = _dedupe(missing_hits + missing)[:8]

        compliance = _dedupe(compliance)
        domain_phrase = domain.lower() if domain != "General / not specified" else "an unspecified"
        summary_core = re.split(r"(?<=[.!?])\s+", text.strip())[0]
        if len(summary_core) > 160:
            summary_core = summary_core[:160].rsplit(" ", 1)[0] + "..."
        summary_core = summary_core.rstrip(" .")
        return {
            "summary": f"Client request in the {domain_phrase} domain: {summary_core}.",
            "business_domain": domain,
            "goals": goals,
            "functional_requirements": _dedupe(functional)[:10],
            "non_functional_requirements": _dedupe(nonfunc),
            "constraints": constraints,
            "platforms": platforms,
            "integrations": _dedupe(integrations),
            "ai_opportunities": ai_items,
            "compliance_considerations": compliance,
            "timeline": timeline,
            "budget": budget,
            "missing_information": missing,
        }

    # --------------------------------------------------------------------- blueprint
    def _blueprint(self, ctx: dict) -> dict:
        req = ctx.get("requirements", {})
        cls = ctx.get("classification", {})
        cx = ctx.get("complexity", {})
        level = cx.get("level", "Medium")
        cat = "General" if cls.get("is_uncertain") else cls.get("top_category", "General")
        platforms = [p.lower() for p in req.get("platforms", [])]
        has_web, has_mobile = "web" in platforms, "mobile" in platforms
        blob = " ".join(req.get("functional_requirements", []) + req.get("non_functional_requirements", [])
                        + req.get("integrations", []) + [ctx.get("inquiry", "")]).lower()
        integrations = req.get("integrations", [])
        ai_items = req.get("ai_opportunities", [])
        realtime = _find(r"real-?time|live (?:data|updates?|tracking|feed|location)|\bgps\b|tracking", blob)
        gps = _find(r"\bgps\b|maps|geolocation|telematics", blob)
        notif = any("Notification" in i or "WhatsApp" in i for i in integrations)
        offline = _find(r"offline", blob)
        seo = _find(r"\bseo\b|website|landing|catalogue|ecommerce|online store|blog", blob)
        high = level == "High"

        # ---- stack
        if cat == "Cloud/DevOps":
            frontend = "Not applicable - infrastructure project (operational dashboards via Grafana)"
            backend = "Existing application code; automation in Bash/Python and GitHub Actions workflows"
            database = "Managed database service (RDS / Cloud SQL) with automated backups and restore tests"
            infra = "Terraform (IaC), Kubernetes or managed containers, Prometheus + Grafana, centralised logging"
        else:
            if cat == "Data Analytics" and not has_mobile:
                frontend = "BI layer: Metabase or Power BI (Streamlit for custom views)"
            elif cat == "Automation" and not has_web and not has_mobile:
                frontend = "No end-user UI; optional lightweight admin page for run status and logs"
            elif has_mobile and has_web:
                frontend = "Flutter (mobile) + React with TypeScript (web)"
            elif has_mobile:
                frontend = "Flutter (iOS + Android)" + (" with local SQLite storage and background sync" if offline else "")
            else:
                frontend = "React with TypeScript" + (" (Next.js for SEO-critical pages)" if seo else "")

            if cat == "Data Analytics":
                backend = "Python ETL (pandas / dbt) orchestrated with Airflow or Prefect"
                database = "PostgreSQL warehouse (BigQuery / Snowflake if data volume grows)"
            elif cat == "Automation":
                backend = "Python workers (FastAPI + Celery); n8n for simple connectors"
                database = "PostgreSQL for job state and audit logs"
            else:
                backend = "FastAPI (Python)" + (" with WebSockets and Redis pub/sub for live updates" if realtime else "")
                if notif or high:
                    backend += "; Celery workers for background jobs"
                database = "PostgreSQL" + (" with PostGIS for geospatial queries" if gps else "")
                if realtime or high:
                    database += " + Redis cache"
            infra = "Docker, GitHub Actions CI/CD, cloud-hosted (AWS / Azure / GCP)"
            if high:
                infra += "; Kubernetes or managed containers, Prometheus/Grafana monitoring"

        ai_ml = None
        if ai_items:
            models = _dedupe([MODEL_FOR.get(a, MODEL_FOR["Predictive modelling"]) for a in ai_items])
            ai_ml = "; ".join(models) + " - subject to data availability and a feasibility check"
        rationale = (f"Chosen for a {level.lower()}-complexity {cat} project"
                     f"{' with live tracking needs' if realtime else ''}"
                     f"{' and AI components' if ai_items else ''}: mainstream, well-supported tools that keep hiring and maintenance easy.")

        # ---- components
        comps = []
        if cat not in ("Cloud/DevOps",):
            if "No end-user UI" not in frontend and "BI layer" not in frontend:
                comps.append({"name": "Client application", "responsibility": "User interface for " + (", ".join(platforms) or "end users")})
            comps.append({"name": "API / application core", "responsibility": "Business logic, authentication and data access"})
        else:
            comps.append({"name": "Infrastructure-as-code repository", "responsibility": "Reproducible environments and policy"})
            comps.append({"name": "CI/CD pipelines", "responsibility": "Build, test, deploy and rollback"})
            comps.append({"name": "Observability stack", "responsibility": "Metrics, logs, alerts and dashboards"})
        comps.append({"name": "Data store", "responsibility": "Persistent storage, backups and migrations"})
        if gps:
            comps.append({"name": "Location ingestion service", "responsibility": "Receive, validate and store device/location updates"})
        if notif:
            comps.append({"name": "Notification service", "responsibility": "Email / SMS / push / WhatsApp delivery with retries"})
        if ai_items:
            comps.append({"name": "ML service", "responsibility": "Model training pipeline, versioning and inference API"})
        if any("Payment" in i for i in integrations):
            comps.append({"name": "Payment module", "responsibility": "Checkout, webhooks and reconciliation"})
        if len(integrations) >= 2:
            comps.append({"name": "Integration layer", "responsibility": "Adapters for " + ", ".join(integrations[:3])})
        if _find(r"dashboard|report", blob) and cat != "Data Analytics":
            comps.append({"name": "Reporting module", "responsibility": "Dashboards and exports for stakeholders"})

        style = ("Service-oriented: separate API, background workers and ML service" if high
                 else "Modular monolith with background workers" if level == "Medium"
                 else "Simple modular monolith")
        overview = (f"{style}. " + "Components: " + ", ".join(c["name"] for c in comps) + ". "
                    "Start with the smallest slice that delivers the core requirements, then add integrations"
                    + (" and AI features once data quality is confirmed." if ai_items else "."))

        # ---- roadmap
        mult = {"Low": 1.0, "Medium": 1.6, "High": 2.4}.get(level, 1.6)
        funcs = req.get("functional_requirements", [])
        w = lambda base: max(1, round(base * mult))
        roadmap = [
            {"name": "Discovery and requirement finalisation", "duration_weeks": w(1),
             "deliverables": ["Resolve open questions", "Signed-off scope and success metrics"]},
            {"name": "Architecture and design", "duration_weeks": w(1),
             "deliverables": ["Architecture decision record", "UX wireframes / data model"]},
            {"name": "MVP build", "duration_weeks": w(3),
             "deliverables": funcs[:3] or ["Core features"]},
        ]
        if integrations or ai_items:
            roadmap.append({"name": "Integrations" + (" and AI" if ai_items else ""), "duration_weeks": w(2),
                            "deliverables": (integrations[:2] + ai_items[:1]) or ["Integrations"]})
        roadmap.append({"name": "Testing, hardening and launch", "duration_weeks": w(2),
                        "deliverables": ["Automated and user acceptance testing", "Production deployment and monitoring"]})

        # ---- risks
        risks = []
        if gps:
            risks.append({"risk": "GPS / device data may be unreliable or intermittent",
                          "mitigation": "Buffer updates on device, validate readings, show data freshness in UI"})
        if integrations:
            risks.append({"risk": "Third-party API dependencies, rate limits and changes",
                          "mitigation": "Adapter layer, retries with back-off, contract tests, sandbox accounts early"})
        if ai_items:
            risks.append({"risk": "Insufficient or low-quality data limits model accuracy",
                          "mitigation": "Run a data audit and baseline model before committing to targets"})
        if req.get("compliance_considerations"):
            risks.append({"risk": "Regulatory or privacy non-compliance",
                          "mitigation": "Confirm obligations up front; encrypt data, minimise retention, audit access"})
        if realtime:
            risks.append({"risk": "Latency and scaling problems under live load",
                          "mitigation": "Load-test early; use caching and asynchronous processing"})
        if len(req.get("missing_information", [])) >= 3:
            risks.append({"risk": "Scope creep caused by unresolved requirements",
                          "mitigation": "Close open questions in discovery; change-control for new scope"})
        if not risks:
            risks.append({"risk": "Requirements may shift once users see the first version",
                          "mitigation": "Short iterations with stakeholder demos"})

        oq = [f"Please clarify: {m}" for m in req.get("missing_information", [])[:6]]
        assumptions = ["Cloud-hosted deployment unless the client specifies otherwise",
                       "MVP-first delivery with iterative releases"]
        if ai_items:
            assumptions.append("AI model feasibility depends on the data the client can provide")
        if cls.get("is_uncertain"):
            assumptions.append("Project category was classified with low confidence; confirm scope with the client")

        return {
            "architecture_style": style,
            "architecture_overview": overview,
            "components": comps,
            "tech_stack": {"backend": backend, "frontend": frontend, "database": database,
                           "ai_ml": ai_ml, "infrastructure": infra, "integrations": integrations,
                           "rationale": rationale},
            "roadmap": roadmap,
            "risks": risks,
            "assumptions": assumptions,
            "open_questions": oq,
        }
