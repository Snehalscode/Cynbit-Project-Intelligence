"""
Synthetic dataset generator for Cynbit Project Intelligence.

Produces data/raw/inquiries.csv (columns: text, category).

IMPORTANT - READ BEFORE TRUSTING ANY METRIC
-------------------------------------------
The data is generated from hand-written templates with random slot filling.
Because train and test rows come from the same templates, accuracy measured on a
random split of this file is OPTIMISTIC. The honest number is the one measured on
data/raw/handwritten_test.csv, which is never used for training.

To make the task less trivial we deliberately add: shared vocabulary across
categories, vague/short inquiries, and "secondary need" noise from another category.

Run:  python data/generate_synthetic.py
"""
from __future__ import annotations

import csv
import random
import re
from pathlib import Path

SEED = 42
N_PER_CLASS = 160
OUT_PATH = Path(__file__).resolve().parent / "raw" / "inquiries.csv"

DOMAINS = [
    "retail chain", "logistics company", "private hospital", "school", "regional bank",
    "real estate agency", "restaurant group", "manufacturing plant", "hotel chain",
    "farm cooperative", "law firm", "travel agency", "insurance firm", "HR consultancy",
    "e-learning startup", "telecom provider", "non-profit", "gym chain", "pharmacy",
    "construction company", "clothing brand", "car dealership", "media house", "clinic",
]

POOLS = {
    "ml_target": ["customer churn", "equipment failures", "next quarter sales", "loan defaults",
                  "delivery delays", "patient no-shows", "stock-outs", "employee attrition",
                  "product demand", "late payments", "machine downtime", "energy usage"],
    "ai_data": ["customer emails", "scanned documents", "product photos", "call recordings",
                "support tickets", "invoices", "CCTV footage", "reviews", "contracts", "resumes"],
    "entity": ["customers", "orders", "patients", "students", "products", "staff", "vehicles",
               "shipments", "bookings", "suppliers", "members", "tenants"],
    "tool": ["Excel", "Tally", "Salesforce", "Shopify", "Slack", "Google Sheets", "SAP",
             "QuickBooks", "HubSpot", "Zoho", "WhatsApp", "Gmail"],
    "cloud": ["AWS", "Azure", "Google Cloud", "the cloud", "DigitalOcean"],
    "topic": ["sales", "attendance", "inventory", "marketing spend", "customer behaviour",
              "profit margins", "support performance", "website traffic", "production output",
              "employee productivity", "delivery times", "revenue"],
    "biz_system": ["inventory management", "staff scheduling", "dynamic pricing", "customer support",
                   "quality inspection", "route planning", "candidate screening", "document review",
                   "lead scoring", "appointment management", "claims processing", "energy management"],
    "web_thing": ["a customer portal", "an ecommerce website", "a booking website",
                  "a company website with a CMS", "a SaaS web application", "an admin dashboard",
                  "a marketplace website", "a responsive landing page", "a web based CRM",
                  "a membership website with login", "an online quotation tool",
                  "a vendor registration portal"],
    "mobile_thing": ["an Android app", "an iOS and Android app", "a React Native app",
                     "a Flutter app", "a mobile app", "an iPhone app", "a cross platform mobile app"],
}

NEEDS = {
    "AI/ML": [
        "a machine learning model to predict {ml_target}",
        "an AI chatbot that answers questions using our {ai_data}",
        "a recommendation engine for our {entity}",
        "image recognition to detect defects in {ai_data}",
        "a forecasting model for {ml_target}",
        "AI to automatically classify {ai_data}",
        "sentiment analysis on {ai_data}",
        "an AI assistant for our support team",
        "OCR and NLP to extract information from {ai_data}",
        "a fraud and anomaly detection model",
        "a computer vision solution that works on {ai_data}",
        "an LLM powered summarisation tool for {ai_data}",
        "predictive analytics using artificial intelligence for {ml_target}",
        "natural language search across {ai_data}",
        "a neural network that can predict {ml_target}",
        "speech to text transcription and intent detection on {ai_data}",
        "an AI-powered {biz_system} system",
        "AI powered {biz_system} for our {entity}",
        "a smart {biz_system} solution using machine learning",
        "to add AI to our existing {biz_system} process",
    ],
    "Web Development": [
        "{web_thing}",
        "{web_thing} where {entity} can log in",
        "a responsive website for our business with SEO",
        "{web_thing} with online payments",
        "a web application to manage {entity}",
        "a browser based tool for tracking {entity}",
        "a redesign of our existing website",
        "an online store with a product catalogue and checkout",
        "a web platform connecting {entity} with our team",
        "a content website with a blog and contact forms",
        "{web_thing} built with React and Node",
        "a Django or Laravel web application for {entity}",
        "a full stack web app with user roles and an admin area",
        "a progressive web app for {entity}",
    ],
    "Mobile Development": [
        "{mobile_thing} for our {entity}",
        "{mobile_thing} with push notifications",
        "{mobile_thing} available on the Play Store and App Store",
        "{mobile_thing} that works offline",
        "a mobile app for field staff to manage {entity}",
        "{mobile_thing} with GPS and camera features",
        "a native Android application for {entity}",
        "a swift iOS application for our {entity}",
        "a mobile ordering app for {entity}",
        "{mobile_thing} with in-app payments",
        "a companion app for phones and tablets",
        "{mobile_thing} so {entity} can use it on their phones",
    ],
    "Cloud/DevOps": [
        "to migrate our servers to {cloud}",
        "CI/CD pipelines for our application",
        "to containerise our apps with Docker and Kubernetes",
        "infrastructure as code using Terraform on {cloud}",
        "help reducing our {cloud} costs",
        "monitoring, logging and alerting for our infrastructure",
        "high availability and disaster recovery on {cloud}",
        "to move from on-premise servers to {cloud}",
        "automated deployments with zero downtime",
        "to secure our cloud environment and manage secrets",
        "auto scaling so the system survives traffic spikes",
        "a DevOps engineer to set up staging and production on {cloud}",
        "a multi region deployment with load balancing",
        "to move our database and storage to {cloud}",
    ],
    "Automation": [
        "to automate invoice processing between {tool} and our accounts",
        "to automate repetitive data entry from {tool}",
        "a workflow automation for approvals",
        "automatic daily reports sent by email",
        "RPA bots to handle manual back office work",
        "to integrate {tool} and {tool} so nobody retypes {entity}",
        "automatic follow up emails and reminders for {entity}",
        "a script to scrape competitor prices every night",
        "to auto generate documents and contracts from templates",
        "to sync spreadsheets with {tool} automatically",
        "to automate employee onboarding steps",
        "a bot that downloads files from a portal and saves them",
        "automated notifications to {entity} through {tool}",
        "to eliminate manual copy paste between systems",
    ],
    "Data Analytics": [
        "a dashboard to visualise {topic}",
        "Power BI or Tableau reports for {topic}",
        "a data warehouse combining data from {tool} and other sources",
        "KPI reporting on {topic} for management",
        "analysis of {topic} to find trends",
        "ETL pipelines to clean and merge our data",
        "business intelligence on {topic}",
        "monthly analytics reports covering {topic}",
        "a single view of {topic} across all branches",
        "customer cohort and retention analysis",
        "SQL reporting and charts for {topic}",
        "to analyse survey data and present insights",
        "a data lake and reporting layer",
        "one report that compares {topic} and {topic}",
    ],
}

OPENERS = [
    "We are a {domain} and need {need}.",
    "Looking for {need} for our {domain}.",
    "Our {domain} wants {need}.",
    "Can you build {need}? We run a {domain}.",
    "Hi, I run a {domain}. We would like {need}.",
    "Need help with {need}.",
    "We are a {domain}. Currently everything is manual and we want {need}.",
    "I represent a {domain}. Our requirement: {need}.",
    "{need} for a {domain} - what would it take?",
    "We have a project: {need}. Company type: {domain}.",
]

EXTRAS = [
    "We have about {n} users.",
    "Budget is around {b}.",
    "We want it live in {t}.",
    "Our team is small and non-technical.",
    "We currently use spreadsheets.",
    "It should be secure and easy to use.",
    "We already have some data in Excel.",
    "Reports for management would be nice.",
    "It needs to work with our existing system.",
    "Not sure about the technical details.",
    "Open to your suggestions.",
    "Please share a rough estimate.",
    "We have a few people who can test it.",
]

CATEGORIES = list(NEEDS.keys())


def _fill(template: str, rng: random.Random) -> str:
    return re.sub(r"\{(\w+)\}", lambda m: rng.choice(POOLS[m.group(1)]), template)


def _extra(rng: random.Random) -> str:
    e = rng.choice(EXTRAS)
    return e.format(n=rng.choice(["50", "200", "1000", "5000"]),
                    b=rng.choice(["$3000", "$10k", "5 lakh", "$25,000", "INR 8 lakh"]),
                    t=rng.choice(["6 weeks", "3 months", "2 months", "4 months"]))


def make_inquiry(category: str, rng: random.Random) -> str:
    need = _fill(rng.choice(NEEDS[category]), rng)
    domain = rng.choice(DOMAINS)
    style = rng.random()
    if style < 0.15:  # vague, short
        text = rng.choice(["need {need}", "{need} please", "looking for {need}"]).format(need=need)
    else:
        text = rng.choice(OPENERS).format(need=need, domain=domain)
    for _ in range(rng.choice([0, 1, 1, 2])):
        text += " " + _extra(rng)
    if rng.random() < 0.30:  # cross-category noise; label stays the primary need
        other = rng.choice([c for c in CATEGORIES if c != category])
        text += " Later we may also want " + _fill(rng.choice(NEEDS[other]), rng) + "."
    if rng.random() < 0.25:
        text = text.lower()
    return text


def generate(n_per_class: int = N_PER_CLASS, seed: int = SEED) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    rows, seen = [], set()
    for cat in CATEGORIES:
        count, attempts = 0, 0
        while count < n_per_class and attempts < n_per_class * 50:
            attempts += 1
            text = make_inquiry(cat, rng)
            if text in seen:
                continue
            seen.add(text)
            rows.append((text, cat))
            count += 1
    rng.shuffle(rows)
    return rows


def main() -> None:
    rows = generate()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["text", "category"])
        w.writerows(rows)
    print(f"Wrote {len(rows)} synthetic inquiries to {OUT_PATH}")


if __name__ == "__main__":
    main()
