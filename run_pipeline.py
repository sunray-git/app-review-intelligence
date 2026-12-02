#!/usr/bin/env python3
"""
App Review Intelligence — main pipeline entry point.

Usage:
    python run_pipeline.py --app "Signal" --platform ios --days 30
    python run_pipeline.py --app "Signal" --platform both --days 30 --create-jira-tickets
    python run_pipeline.py --app "Signal" --platform android --days 30 --create-jira-tickets --dry-run
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml


APPS_CONFIG = Path("config/apps.yaml")


# ── App registry helpers ──────────────────────────────────────────────────────

def _load_apps() -> dict:
    if APPS_CONFIG.exists():
        data = yaml.safe_load(APPS_CONFIG.read_text()) or {}
        return data.get("apps", {})
    return {}


def _save_app(app_name: str, platform: str, app_id: str) -> None:
    apps = _load_apps()
    if app_name not in apps:
        apps[app_name] = {}
    key = "ios_id" if platform == "ios" else "android_package"
    apps[app_name][key] = app_id
    APPS_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    APPS_CONFIG.write_text(yaml.dump({"apps": apps}, default_flow_style=False))


def _resolve_app(app_name: str, platform: str, apps: dict) -> dict:
    """
    Return app config dict for the requested app+platform.
    If IDs are missing, search the stores interactively and persist to apps.yaml.
    """
    app_cfg = dict(apps.get(app_name, {}))

    if platform in ("ios", "both") and "ios_id" not in app_cfg:
        from lookup.app_lookup import search_ios, print_results
        print(f"\nSearching App Store for '{app_name}'...")
        results = search_ios(app_name)
        if not results:
            print(f"No iOS results found for '{app_name}'. Exiting.")
            sys.exit(1)
        print_results(results, "iOS")
        try:
            choice = int(input("\nPick a number: ")) - 1
            selected = results[choice]
        except (ValueError, IndexError):
            print("Invalid selection. Exiting.")
            sys.exit(1)
        _save_app(app_name, "ios", selected["app_id"])
        app_cfg["ios_id"] = selected["app_id"]
        print(f"Saved {app_name} iOS ID ({selected['app_id']}) to config/apps.yaml\n")

    if platform in ("android", "both") and "android_package" not in app_cfg:
        from lookup.app_lookup import search_android, print_results
        print(f"\nSearching Google Play for '{app_name}'...")
        results = search_android(app_name)
        if not results:
            print(f"No Android results found for '{app_name}'. Exiting.")
            sys.exit(1)
        print_results(results, "Android")
        try:
            choice = int(input("\nPick a number: ")) - 1
            selected = results[choice]
        except (ValueError, IndexError):
            print("Invalid selection. Exiting.")
            sys.exit(1)
        _save_app(app_name, "android", selected["app_id"])
        app_cfg["android_package"] = selected["app_id"]
        print(f"Saved {app_name} Android package ({selected['app_id']}) to config/apps.yaml\n")

    return app_cfg


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run(args: argparse.Namespace) -> None:
    apps    = _load_apps()
    app_cfg = _resolve_app(args.app, args.platform, apps)

    frames = []

    if args.platform in ("android", "both") and "android_package" in app_cfg:
        from scrapers.android_scraper import fetch_reviews as android_fetch
        print(f"Fetching Android reviews for {args.app} (last {args.days} days)...")
        df = android_fetch(app_cfg["android_package"], days=args.days)
        if df.empty:
            print("  No Android reviews found.")
        else:
            df["platform"] = "Android"
            frames.append(df)
            print(f"  {len(df)} Android reviews fetched.")

    if args.platform in ("ios", "both") and "ios_id" in app_cfg:
        from scrapers.ios_scraper import fetch_reviews as ios_fetch
        print(f"Fetching iOS reviews for {args.app} (last {args.days} days)...")
        df = ios_fetch(app_cfg["ios_id"], days=args.days)
        if df.empty:
            print("  No iOS reviews found.")
        else:
            df["platform"] = "iOS"
            frames.append(df)
            print(f"  {len(df)} iOS reviews fetched.")

    if not frames:
        print("No reviews fetched. Exiting.")
        sys.exit(1)

    combined = pd.concat(frames, ignore_index=True)
    print(f"\nTotal reviews: {len(combined)}")

    # Sentiment
    print("\nRunning sentiment analysis...")
    from sentiment.predict import run_sentiment
    combined = run_sentiment(combined, model_path=args.model_path)
    pos = (combined["sentiment"] == "Positive").sum()
    neu = (combined["sentiment"] == "Neutral").sum()
    neg = (combined["sentiment"] == "Negative").sum()
    print(f"  Positive: {pos}  Neutral: {neu}  Negative: {neg}")

    # Report
    print("\nGenerating report...")
    from reports.generate import generate_report
    zip_path = generate_report(
        combined,
        app_name=args.app,
        platform=args.platform,
        days=args.days,
    )
    print(f"  Report saved: {zip_path}")

    # Jira (optional)
    if args.create_jira_tickets:
        print("\nCreating Jira tickets...")
        from jira_integration.create_tickets import create_tickets
        create_tickets(combined, app_name=args.app, dry_run=args.dry_run)

    print("\nDone.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="App Review Intelligence Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py --app "Signal" --platform ios --days 30
  python run_pipeline.py --app "Signal" --platform both --days 30 --create-jira-tickets
  python run_pipeline.py --app "Signal" --platform android --create-jira-tickets --dry-run
        """,
    )
    parser.add_argument("--app",      required=True,
                        help="App name (e.g., Signal, Telegram)")
    parser.add_argument("--platform", choices=["ios", "android", "both"],
                        default="both",
                        help="Platform to fetch reviews from (default: both)")
    parser.add_argument("--days",     type=int, default=30,
                        help="Number of past days to analyze (default: 30)")
    parser.add_argument("--model-path", dest="model_path",
                        default="sentiment/model",
                        help="Path to trained sentiment model directory")
    parser.add_argument("--create-jira-tickets", action="store_true",
                        help="Create Jira bug tickets for negative reviews")
    parser.add_argument("--dry-run",  action="store_true",
                        help="Build Jira tickets but do not POST (requires --create-jira-tickets)")
    args = parser.parse_args()

    if args.dry_run and not args.create_jira_tickets:
        parser.error("--dry-run requires --create-jira-tickets")

    run(args)


if __name__ == "__main__":
    main()
