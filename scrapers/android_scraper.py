from google_play_scraper import reviews, Sort
import pandas as pd
import datetime


def fetch_reviews(package_id: str, days: int = 30, count: int = 300,
                  lang: str = "en", country: str = "us") -> pd.DataFrame:
    """
    Fetch reviews from Google Play Store for any app.

    Args:
        package_id: Android package ID (e.g., org.thoughtcrime.securesms)
        days:       Only return reviews from the last N days
        count:      Max reviews to fetch from the API
        lang:       Language code
        country:    Country code

    Returns:
        DataFrame with columns: review_id, user, rating, title, review, date
    """
    result, _ = reviews(
        package_id,
        lang=lang,
        country=country,
        sort=Sort.NEWEST,
        count=count,
    )

    if not result:
        return pd.DataFrame()

    df = pd.DataFrame(result)

    column_map = {
        "reviewId": "review_id",
        "userName": "user",
        "score": "rating",
        "content": "review",
        "at": "date",
    }
    df = df.rename(columns={k: v for k, v in column_map.items() if k in df.columns})

    # Android reviews don't have a title field — set to empty string
    if "title" not in df.columns:
        df["title"] = ""

    df = df[["review_id", "user", "rating", "title", "review", "date"]]
    df["date"] = pd.to_datetime(df["date"]).dt.date

    cutoff = datetime.date.today() - datetime.timedelta(days=days)
    df = df[df["date"] >= cutoff].reset_index(drop=True)

    return df
