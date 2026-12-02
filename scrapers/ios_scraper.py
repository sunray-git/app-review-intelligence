import requests
import pandas as pd
import datetime


def fetch_reviews(app_id: str, days: int = 30, country: str = "us") -> pd.DataFrame:
    """
    Fetch reviews from Apple App Store RSS feed for any app.

    Args:
        app_id:  Numeric App Store ID, with or without 'id' prefix (e.g., '874139669')
        days:    Only return reviews from the last N days
        country: Two-letter country code

    Returns:
        DataFrame with columns: review_id, user, rating, title, review, date
    """
    numeric_id = str(app_id).lstrip("id")
    cutoff = datetime.datetime.utcnow() - datetime.timedelta(days=days)
    all_reviews = []

    for page in range(1, 11):  # iTunes RSS caps at 10 pages (~500 reviews)
        url = (
            f"https://itunes.apple.com/rss/customerreviews/"
            f"page={page}/id={numeric_id}/sortby=mostrecent/json"
        )
        try:
            response = requests.get(url, timeout=10)
        except requests.RequestException:
            break

        if response.status_code != 200:
            break

        entries = response.json().get("feed", {}).get("entry", [])
        if not entries or len(entries) < 2:
            break  # First entry is app metadata; < 2 means no reviews

        stop = False
        for entry in entries[1:]:
            raw_date = entry.get("updated", {}).get("label", "")
            try:
                review_dt = datetime.datetime.fromisoformat(raw_date[:19])
            except ValueError:
                continue

            if review_dt < cutoff:
                stop = True
                break

            all_reviews.append({
                "review_id": entry.get("id", {}).get("label", ""),
                "user":      entry.get("author", {}).get("name", {}).get("label", ""),
                "rating":    int(entry.get("im:rating", {}).get("label", 0)),
                "title":     entry.get("title", {}).get("label", ""),
                "review":    entry.get("content", {}).get("label", ""),
                "date":      review_dt.date(),
            })

        if stop:
            break

    return pd.DataFrame(all_reviews) if all_reviews else pd.DataFrame()
