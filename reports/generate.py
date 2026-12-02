import os
import datetime
import zipfile
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from fpdf import FPDF


def _safe(text: str) -> str:
    """Strip characters that cannot be encoded in latin-1 (fpdf default)."""
    return text.encode("latin-1", errors="replace").decode("latin-1")


def generate_report(df: pd.DataFrame, app_name: str, platform: str,
                    days: int, output_dir: str = ".") -> str:
    """
    Generate a full report package: Excel + charts + PDF → ZIP.

    Args:
        df:         DataFrame with columns: review, rating, sentiment, date, platform
        app_name:   Name used in filenames and titles
        platform:   ios / android / both
        days:       Number of days the data covers
        output_dir: Where to write output files

    Returns:
        Path to the final ZIP file
    """
    today = datetime.date.today()
    base = f"{app_name}_{platform.capitalize()}_Last{days}Days_{today}"
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    excel_path    = out / f"{base}_Reviews.xlsx"
    rating_chart  = out / f"{base}_RatingDist.png"
    sentiment_chart = out / f"{base}_Sentiment.png"
    wordcloud_path = out / f"{base}_WordCloud.png"
    pdf_path      = out / f"{base}_Report.pdf"
    zip_path      = out / f"{base}_Package.zip"

    # ── Excel ─────────────────────────────────────────────────────────────
    df.to_excel(excel_path, index=False)

    # ── Rating distribution ───────────────────────────────────────────────
    rating_counts = df["rating"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(rating_counts.index.astype(str), rating_counts.values, color="#4C72B0")
    ax.set_title(f"{app_name} — Rating Distribution")
    ax.set_xlabel("Stars")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(rating_chart)
    plt.close(fig)

    # ── Sentiment pie ─────────────────────────────────────────────────────
    sentiment_counts = df["sentiment"].value_counts()
    colors = {"Positive": "#2ecc71", "Neutral": "#f1c40f", "Negative": "#e74c3c"}
    chart_colors = [colors.get(s, "#95a5a6") for s in sentiment_counts.index]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.pie(sentiment_counts.values, labels=sentiment_counts.index,
           autopct="%1.1f%%", colors=chart_colors)
    ax.set_title(f"{app_name} — Sentiment Breakdown")
    fig.tight_layout()
    fig.savefig(sentiment_chart)
    plt.close(fig)

    # ── Word cloud ────────────────────────────────────────────────────────
    all_text = " ".join(df["review"].dropna().astype(str).tolist())
    wc = WordCloud(width=800, height=400, background_color="white").generate(all_text)
    wc.to_file(str(wordcloud_path))

    # ── Top keywords ──────────────────────────────────────────────────────
    words = re.findall(r"\b\w+\b", all_text.lower())
    stopwords = WordCloud().stopwords
    filtered = [w for w in words if w not in stopwords and len(w) > 2]
    top_keywords = Counter(filtered).most_common(10)

    # ── PDF ───────────────────────────────────────────────────────────────
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10,
             _safe(f"{app_name} Review Report - Last {days} Days ({platform.upper()})"),
             ln=True, align="C")
    pdf.ln(5)

    pdf.set_font("Arial", "", 12)
    pdf.cell(0, 8, _safe(f"Date: {today}"), ln=True)
    pdf.cell(0, 8, _safe(f"Total Reviews: {len(df)}"), ln=True)
    pdf.cell(0, 8,
             _safe(f"Positive: {sentiment_counts.get('Positive', 0)}  "
             f"Neutral: {sentiment_counts.get('Neutral', 0)}  "
             f"Negative: {sentiment_counts.get('Negative', 0)}"), ln=True)
    pdf.ln(5)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Top Keywords:", ln=True)
    pdf.set_font("Arial", "", 11)
    for word, freq in top_keywords:
        pdf.cell(0, 7, _safe(f"  {word}: {freq}"), ln=True)

    pdf.add_page()
    pdf.image(str(rating_chart), w=180)
    pdf.add_page()
    pdf.image(str(sentiment_chart), w=180)
    pdf.add_page()
    pdf.image(str(wordcloud_path), w=180)
    pdf.output(str(pdf_path))

    # ── ZIP ───────────────────────────────────────────────────────────────
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in [excel_path, pdf_path, rating_chart, sentiment_chart, wordcloud_path]:
            zf.write(f, arcname=f.name)

    # Clean up loose files
    for f in [excel_path, pdf_path, rating_chart, sentiment_chart, wordcloud_path]:
        os.remove(f)

    return str(zip_path)
