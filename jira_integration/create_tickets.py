"""
Create Jira bug tickets from negative app reviews.

Title generation tiers (auto-selected based on what's available):
  1. OpenAI GPT  — if OPENAI_API_KEY is set in .env
  2. Ollama      — if OLLAMA_MODEL is set in .env and ollama is running locally
  3. Rule-based  — always available, no dependencies

Jira project config is read from config/jira.yaml.
Credentials are read from .env.
"""

import os
import sys
import re
from collections import defaultdict
from pathlib import Path
from typing import List, Dict

import requests
import pandas as pd
import yaml
from dotenv import load_dotenv
from requests.auth import HTTPBasicAuth
from tqdm import tqdm

load_dotenv(".env")

JIRA_URL        = os.getenv("JIRA_URL", "").rstrip("/")
JIRA_USER       = os.getenv("JIRA_USER", "")
JIRA_API_TOKEN  = os.getenv("JIRA_API_TOKEN", "")
OPENAI_API_KEY  = os.getenv("OPENAI_API_KEY", "")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "")

THEMES = {
    "Safe Browsing":  ["safe browsing", "phishing", "malware", "security"],
    "Call Blocking":  ["block", "spam call", "caller id", "robocall"],
    "App Crash":      ["crash", "freeze", "hang", "shut down", "not working"],
    "Performance":    ["slow", "lag", "battery", "drain", "performance"],
    "Installation":   ["install", "update", "download", "setup", "won't open"],
    "Connectivity":   ["network", "connection", "internet", "wifi", "offline"],
    "Notifications":  ["notification", "alert", "push", "pop-up"],
    "Login / Auth":   ["login", "sign in", "password", "account", "authenticate"],
}


# ── Title generation ──────────────────────────────────────────────────────────

def _rule_based_title(theme: str, reviews: List[str]) -> str:
    words = re.findall(r"\b\w+\b", " ".join(reviews).lower())
    stopwords = {"the", "a", "an", "is", "it", "in", "on", "and", "or",
                 "to", "i", "my", "this", "app", "not", "but", "for"}
    freq = defaultdict(int)
    for w in words:
        if w not in stopwords and len(w) > 3:
            freq[w] += 1
    top = sorted(freq, key=freq.get, reverse=True)[:3]
    keywords = ", ".join(top) if top else "various issues"
    return f"{theme}: {keywords} reported by {len(reviews)} user(s)"


def _ollama_title(theme: str, reviews_text: str) -> str:
    prompt = (
        f"Create a concise technical Jira bug title (max 80 chars) for these "
        f"user complaints about {theme}:\n{reviews_text}"
    )
    try:
        resp = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=30,
        )
        return resp.json().get("response", "").strip()[:80]
    except Exception:
        return ""


def _openai_title(theme: str, reviews_text: str) -> str:
    try:
        import openai
        openai.api_key = OPENAI_API_KEY
        completion = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[{
                "role": "user",
                "content": (
                    f"Create a concise technical Jira bug title (max 80 chars) "
                    f"for these user complaints about {theme}:\n{reviews_text}"
                ),
            }],
        )
        return completion.choices[0].message.content.strip()[:80]
    except Exception:
        return ""


def generate_title(theme: str, reviews: List[str]) -> str:
    """Pick the best available title generation strategy."""
    reviews_text = "\n".join(reviews[:5])

    if OPENAI_API_KEY:
        title = _openai_title(theme, reviews_text)
        if title:
            return title

    if OLLAMA_MODEL:
        title = _ollama_title(theme, reviews_text)
        if title:
            return title

    return _rule_based_title(theme, reviews)


# ── Grouping ─────────────────────────────────────────────────────────────────

def group_reviews(reviews: List[str]) -> Dict[str, List[str]]:
    grouped   = defaultdict(list)
    ungrouped = []

    for review in reviews:
        lower = review.lower()
        matched = False
        for theme, keywords in THEMES.items():
            if any(kw in lower for kw in keywords):
                grouped[theme].append(review)
                matched = True
                break
        if not matched:
            ungrouped.append(review)

    return dict(grouped), ungrouped


# ── Jira ──────────────────────────────────────────────────────────────────────

def _load_jira_config() -> Dict:
    config_path = Path("config/jira.yaml")
    if not config_path.exists():
        return {}
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def _check_credentials() -> bool:
    missing = [k for k, v in {
        "JIRA_URL": JIRA_URL,
        "JIRA_USER": JIRA_USER,
        "JIRA_API_TOKEN": JIRA_API_TOKEN,
    }.items() if not v]

    if missing:
        print(
            f"\nMissing Jira credentials: {', '.join(missing)}\n"
            f"Add them to your .env file. See .env.example for the format.\n"
            f"Get your Jira API token at: "
            f"https://id.atlassian.com/manage-profile/security/api-tokens\n"
        )
        return False
    return True


def _create_issue(payload: Dict, auth: HTTPBasicAuth) -> str:
    """POST to Jira and return issue key, or empty string on failure."""
    resp = requests.post(
        f"{JIRA_URL}/rest/api/2/issue",
        json=payload,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        auth=auth,
        timeout=15,
    )
    if resp.status_code == 201:
        return resp.json().get("key", "")
    print(f"  Jira error {resp.status_code}: {resp.text[:200]}")
    return ""


def create_tickets(df: pd.DataFrame, app_name: str,
                   dry_run: bool = False) -> pd.DataFrame:
    """
    Create Jira bug tickets from the negative reviews in df.

    Args:
        df:       DataFrame that includes 'review' and 'sentiment' columns
        app_name: Used in Jira labels and descriptions
        dry_run:  If True, build tickets but do not POST to Jira

    Returns:
        DataFrame summarising all tickets (created or simulated)
    """
    if not _check_credentials():
        sys.exit(1)

    jira_cfg = _load_jira_config()
    project_key   = jira_cfg.get("project_key", "")
    issue_type    = jira_cfg.get("issue_type", "Bug")
    base_labels   = jira_cfg.get("labels", ["App_Review"])
    custom_fields = jira_cfg.get("custom_fields", {})

    if not project_key:
        print(
            "No project_key set in config/jira.yaml. "
            "Please edit the file and add your Jira project key."
        )
        sys.exit(1)

    negative = df[df["sentiment"] == "Negative"]["review"].dropna().tolist()
    if not negative:
        print("No negative reviews to file tickets for.")
        return pd.DataFrame()

    print(f"  {len(negative)} negative reviews to process...")

    grouped, ungrouped = group_reviews(negative)
    auth = HTTPBasicAuth(JIRA_USER, JIRA_API_TOKEN)
    records = []

    # Master tickets for grouped themes
    for theme, reviews in grouped.items():
        if len(reviews) < 2:
            ungrouped.extend(reviews)
            continue

        title = generate_title(theme, reviews)
        description = (
            f"*Theme:* {theme}\n"
            f"*App:* {app_name}\n"
            f"*Review count:* {len(reviews)}\n\n"
            + "\n---\n".join(reviews)
        )
        payload = {
            "fields": {
                "project":   {"key": project_key},
                "summary":   title,
                "description": description,
                "issuetype": {"name": issue_type},
                "labels":    base_labels + [app_name.replace(" ", "_")],
                **custom_fields,
            }
        }

        jira_id = ""
        if not dry_run:
            jira_id = _create_issue(payload, auth)

        records.append({
            "type":         "Grouped",
            "theme":        theme,
            "summary":      title,
            "review_count": len(reviews),
            "jira_id":      jira_id,
            "status":       "Simulated" if dry_run or not jira_id else "Created",
        })

    # Individual tickets for ungrouped reviews
    for review in tqdm(ungrouped, desc="Individual tickets"):
        title = generate_title("User Complaint", [review])
        payload = {
            "fields": {
                "project":   {"key": project_key},
                "summary":   title,
                "description": f"*App:* {app_name}\n\n{review}",
                "issuetype": {"name": issue_type},
                "labels":    base_labels + [app_name.replace(" ", "_")],
                **custom_fields,
            }
        }

        jira_id = ""
        if not dry_run:
            jira_id = _create_issue(payload, auth)

        records.append({
            "type":         "Individual",
            "theme":        "Ungrouped",
            "summary":      title,
            "review_count": 1,
            "jira_id":      jira_id,
            "status":       "Simulated" if dry_run or not jira_id else "Created",
        })

    result_df = pd.DataFrame(records)

    created  = (result_df["status"] == "Created").sum()
    simulated = (result_df["status"] == "Simulated").sum()
    print(f"\n  Tickets created : {created}")
    print(f"  Tickets simulated (dry-run): {simulated}")

    report_path = f"{app_name}_jira_report.xlsx"
    result_df.to_excel(report_path, index=False)
    print(f"  Jira report saved: {report_path}")

    return result_df
