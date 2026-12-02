import sys
import pandas as pd
from pathlib import Path


LABEL_MAP = {
    "LABEL_0": "Positive",
    "LABEL_1": "Neutral",
    "LABEL_2": "Negative",
}


def run_sentiment(df: pd.DataFrame, model_path: str = "sentiment/model",
                  text_column: str = "review") -> pd.DataFrame:
    """
    Run sentiment inference on a DataFrame using a local fine-tuned model.

    Args:
        df:           DataFrame with a text column to classify
        model_path:   Path to the saved model directory
        text_column:  Column name containing review text

    Returns:
        DataFrame with added 'sentiment' (Positive/Neutral/Negative)
        and 'sentiment_score' (confidence 0-1) columns
    """
    if not Path(model_path).exists():
        print(
            f"\nSentiment model not found at '{model_path}'.\n"
            f"Train one first:\n"
            f"  python -m sentiment.train --data_path <labeled.csv> --output_dir {model_path}\n"
        )
        sys.exit(1)

    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
    except ImportError:
        print("transformers not installed. Run: pip install transformers torch")
        sys.exit(1)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    classifier = pipeline(
        "sentiment-analysis",
        model=model,
        tokenizer=tokenizer,
        top_k=None,
    )

    texts = df[text_column].fillna("").tolist()
    results = classifier(texts)

    sentiments, scores = [], []
    for result in results:
        top = max(result, key=lambda x: x["score"])
        sentiments.append(LABEL_MAP.get(top["label"], top["label"]))
        scores.append(round(top["score"], 3))

    df = df.copy()
    df["sentiment"] = sentiments
    df["sentiment_score"] = scores
    return df
