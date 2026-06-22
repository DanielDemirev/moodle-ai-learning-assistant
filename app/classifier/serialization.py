"""Tabular serialization for RoBERTa (review §4.2, TaBERT-style).

A student-week feature row becomes a sentence such as:
'total_events is 42, active_days is 3, avg_session_minutes is 18, ...'
which a fine-tuned XLM-RoBERTa head classifies into one of the four
behavioural archetypes.
"""
from app.features.weekly_features import FEATURE_COLUMNS


def serialize_row(row: dict) -> str:
    parts = [f"week is {row['week']}"]
    for col in FEATURE_COLUMNS:
        parts.append(f"{col} is {row[col]}")
    return ", ".join(parts)


def serialize_window(rows: list[dict]) -> str:
    """Serialize a rolling window of weekly rows into one input text."""
    return " [SEP] ".join(serialize_row(r) for r in rows)
