"""Fine-tune XLM-RoBERTa on bootstrap-labelled weekly behaviour windows.

Usage:
    pip install torch transformers datasets scikit-learn
    python -m app.classifier.train_roberta [path/to/logs.xlsx]

Pipeline (review §4.2, tabular serialization):
  1. extract weekly features from the Moodle log
  2. label every rolling window with the heuristic bootstrap classifier
  3. serialize windows as 'feature is value' text
  4. fine-tune xlm-roberta-base with a 4-class head
  5. save to models/roberta-archetype (picked up automatically at runtime)
"""
import sys

import pandas as pd

import config
from app.classifier.heuristic import classify_window
from app.classifier.serialization import serialize_window
from app.extraction.log_parser import load_logs
from app.features.weekly_features import weekly_features


def build_dataset(log_path) -> pd.DataFrame:
    df = load_logs(log_path)
    feat = weekly_features(df)
    w = config.ROLLING_WINDOW_WEEKS
    rows = []
    for uid, u in feat.groupby("user_id"):
        u = u.sort_values("week")
        for end in range(w - 1, len(u)):
            window = u.iloc[end - w + 1 : end + 1]
            label, conf, _ = classify_window(window)
            rows.append(
                {
                    "text": serialize_window(window.to_dict("records")),
                    "label": config.ARCHETYPES.index(label),
                    "bootstrap_confidence": conf,
                }
            )
    data = pd.DataFrame(rows)
    # keep only confident bootstrap labels to reduce noise
    data = data[data["bootstrap_confidence"] >= 0.65].reset_index(drop=True)

    # rebalance: fully inactive windows dominate a long log span; cap the
    # majority class at 2x the largest minority class
    counts = data["label"].value_counts()
    cap = int(counts.drop(counts.idxmax()).max() * 2)
    majority = data[data["label"] == counts.idxmax()].sample(
        n=min(cap, int(counts.max())), random_state=42
    )
    rest = data[data["label"] != counts.idxmax()]
    data = (
        pd.concat([majority, rest]).sample(frac=1, random_state=42).reset_index(drop=True)
    )
    return data


def train(log_path):
    import numpy as np
    from datasets import Dataset
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    data = build_dataset(log_path)
    print(f"Dataset: {len(data)} windows; class distribution:")
    print(data["label"].map(lambda i: config.ARCHETYPES[i]).value_counts())

    train_df, eval_df = train_test_split(
        data, test_size=0.2, stratify=data["label"], random_state=42
    )

    tokenizer = AutoTokenizer.from_pretrained(config.ROBERTA_BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.ROBERTA_BASE_MODEL,
        num_labels=len(config.ARCHETYPES),
        id2label=dict(enumerate(config.ARCHETYPES)),
        label2id={a: i for i, a in enumerate(config.ARCHETYPES)},
    )

    def tok(batch):
        return tokenizer(
            batch["text"], truncation=True, max_length=config.MAX_SEQ_LENGTH,
            padding="max_length",
        )

    ds_train = Dataset.from_pandas(train_df[["text", "label"]]).map(tok, batched=True)
    ds_eval = Dataset.from_pandas(eval_df[["text", "label"]]).map(tok, batched=True)

    def metrics(p):
        preds = np.argmax(p.predictions, axis=1)
        return {
            "accuracy": accuracy_score(p.label_ids, preds),
            "macro_f1": f1_score(p.label_ids, preds, average="macro"),
        }

    args = TrainingArguments(
        output_dir=str(config.ROBERTA_MODEL_DIR / "checkpoints"),
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=20,
    )
    trainer = Trainer(
        model=model, args=args,
        train_dataset=ds_train, eval_dataset=ds_eval,
        compute_metrics=metrics,
    )
    trainer.train()
    print("Final eval:", trainer.evaluate())

    config.ROBERTA_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(config.ROBERTA_MODEL_DIR))
    tokenizer.save_pretrained(str(config.ROBERTA_MODEL_DIR))
    print(f"Saved fine-tuned model to {config.ROBERTA_MODEL_DIR}")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else config.DEFAULT_LOG_FILE
    train(path)
