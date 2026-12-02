"""
Train a custom transformer-based sentiment classifier on app review data.

Expected CSV columns:
    review_text  — the review string
    sentiment    — one of: Positive, Neutral, Negative

Usage:
    python -m sentiment.train \\
        --data_path trainingdata.csv \\
        --output_dir sentiment/model \\
        --model_name distilbert-base-uncased \\
        --epochs 3 \\
        --batch_size 8
"""

import argparse
import pandas as pd
from datasets import Dataset


LABEL_MAP = {"Positive": 0, "Neutral": 1, "Negative": 2}


def main():
    parser = argparse.ArgumentParser(description="Train a custom sentiment model")
    parser.add_argument("--data_path",   required=True, help="Path to labeled CSV")
    parser.add_argument("--output_dir",  default="sentiment/model",
                        help="Directory to save the trained model")
    parser.add_argument("--model_name",  default="distilbert-base-uncased",
                        help="HuggingFace pretrained model name")
    parser.add_argument("--epochs",      type=int, default=3)
    parser.add_argument("--batch_size",  type=int, default=8)
    args = parser.parse_args()

    try:
        from transformers import (AutoTokenizer,
                                   AutoModelForSequenceClassification,
                                   Trainer, TrainingArguments)
    except ImportError:
        print("transformers not installed. Run: pip install transformers torch datasets")
        return

    df = pd.read_csv(args.data_path)
    df["labels"] = df["sentiment"].map(LABEL_MAP)
    df = df.dropna(subset=["labels"])
    df["labels"] = df["labels"].astype(int)

    dataset = Dataset.from_pandas(df[["review_text", "labels"]])
    split = dataset.train_test_split(test_size=0.2)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tokenize(batch):
        return tokenizer(batch["review_text"], truncation=True, padding="max_length")

    train_ds = split["train"].map(tokenize, batched=True)
    test_ds  = split["test"].map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=3
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Model saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
