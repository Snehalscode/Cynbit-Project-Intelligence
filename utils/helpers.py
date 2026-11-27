"""Small shared helpers."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

EXAMPLES = {
    "Logistics tracking platform":
        "I need a web application for a logistics company to track delivery vehicles, monitor fuel "
        "consumption, predict delivery delays and notify customers automatically.",
    "Retail inventory with AI":
        "I want an AI-powered inventory management system for my retail stores. We have 25 stores and "
        "three years of sales data in Excel. Budget around $30k, we want it live in 4 months.",
    "Mobile app for field sales":
        "Our sales reps visit shops all day. They need an Android app to take orders offline and sync "
        "later with our Tally accounts.",
    "Cloud migration":
        "AWS bill doubled last quarter and nobody knows why. We also deploy manually over FTP. Need "
        "automated pipelines, monitoring and cost optimisation, ideally within 6 weeks.",
    "Vague request (low confidence)":
        "We need help with our business processes, not sure what exactly.",
}


def load_env() -> None:
    """Load variables from a local .env file if present (never committed)."""
    load_dotenv(ROOT / ".env", override=False)


def slugify(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (s[:max_len].rstrip("-")) or "inquiry"


def timestamp_slug() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def pct(x: float) -> str:
    return f"{x:.0%}"
