import requests
from typing import List, Dict


def search_ios(name: str, limit: int = 5, country: str = "us") -> List[Dict]:
    """
    Search the iTunes Search API for iOS apps by name.

    Returns a list of dicts with keys: name, app_id, seller, category, rating, store_url
    """
    url = "https://itunes.apple.com/search"
    params = {
        "term": name,
        "entity": "software",
        "country": country,
        "limit": limit,
    }
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"iTunes search failed: {e}")
        return []

    results = []
    for item in response.json().get("results", []):
        results.append({
            "name":      item.get("trackName", ""),
            "app_id":    str(item.get("trackId", "")),
            "seller":    item.get("sellerName", ""),
            "category":  item.get("primaryGenreName", ""),
            "rating":    item.get("averageUserRating", "N/A"),
            "store_url": item.get("trackViewUrl", ""),
        })
    return results


def search_android(name: str, limit: int = 5, lang: str = "en",
                   country: str = "us") -> List[Dict]:
    """
    Search Google Play Store for Android apps by name.

    Returns a list of dicts with keys: name, app_id, developer, score, store_url
    """
    try:
        from google_play_scraper import search
    except ImportError:
        print("google_play_scraper not installed. Run: pip install google-play-scraper")
        return []

    try:
        results_raw = search(name, n_hits=limit, lang=lang, country=country)
    except Exception as e:
        print(f"Google Play search failed: {e}")
        return []

    results = []
    for item in results_raw:
        results.append({
            "name":      item.get("title", ""),
            "app_id":    item.get("appId", ""),
            "developer": item.get("developer", ""),
            "score":     round(item.get("score") or 0, 1),
            "store_url": f"https://play.google.com/store/apps/details?id={item.get('appId', '')}",
        })
    return results


def print_results(results: List[Dict], platform: str) -> None:
    """Pretty-print lookup results to the terminal."""
    if not results:
        print(f"No {platform} results found.")
        return

    print(f"\n{'#':<4} {'App Name':<40} {'ID':<20} {'Developer/Seller'}")
    print("-" * 85)
    for i, r in enumerate(results, 1):
        dev = r.get("seller") or r.get("developer", "")
        print(f"{i:<4} {str(r['name']):<40} {str(r['app_id'] or ''):<20} {dev}")
