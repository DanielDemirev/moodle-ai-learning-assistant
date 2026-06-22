"""Archetype classifier with RoBERTa inference and heuristic fallback.

If a fine-tuned model exists in config.ROBERTA_MODEL_DIR (produced by
train_roberta.py) and transformers/torch are installed, it is used.
Otherwise the system degrades gracefully to the heuristic bootstrap
classifier, so the application is functional before fine-tuning.
"""
import logging

import pandas as pd

import config
from app.classifier.heuristic import classify_window
from app.classifier.serialization import serialize_window

log = logging.getLogger(__name__)


class ArchetypeClassifier:
    def __init__(self):
        self._pipe = None
        self.backend = "heuristic"
        self._try_load_roberta()

    def _try_load_roberta(self):
        if not (config.ROBERTA_MODEL_DIR / "config.json").exists():
            log.info("No fine-tuned RoBERTa found; using heuristic fallback.")
            return
        try:
            from transformers import pipeline  # noqa: deferred heavy import

            self._pipe = pipeline(
                "text-classification",
                model=str(config.ROBERTA_MODEL_DIR),
                tokenizer=str(config.ROBERTA_MODEL_DIR),
                truncation=True,
                max_length=config.MAX_SEQ_LENGTH,
            )
            self.backend = "roberta"
            log.info("Loaded fine-tuned RoBERTa from %s", config.ROBERTA_MODEL_DIR)
        except Exception as e:  # transformers/torch missing or model corrupt
            log.warning("RoBERTa unavailable (%s); using heuristic fallback.", e)

    def classify(self, window: pd.DataFrame) -> dict:
        """Classify one student's rolling window of weekly feature rows."""
        h_label, h_conf, evidence = classify_window(window)
        result = {
            "archetype": h_label,
            "confidence": round(float(h_conf), 2),
            "backend": "heuristic",
            "evidence": evidence,
        }
        if self._pipe is not None:
            text = serialize_window(window.to_dict("records"))
            pred = self._pipe(text)[0]
            result.update(
                archetype=pred["label"],
                confidence=round(float(pred["score"]), 2),
                backend="roberta",
            )
            result["heuristic_agrees"] = pred["label"] == h_label
        return result

    def embed(self, window):
        """CLS-token embedding of a serialized window (review §4.2)."""
        if self._pipe is None:
            return None
        import torch

        text = serialize_window(window.to_dict("records"))
        tok = self._pipe.tokenizer(
            text, truncation=True, max_length=config.MAX_SEQ_LENGTH,
            return_tensors="pt",
        )
        with torch.no_grad():
            out = self._pipe.model.base_model(**tok)
        return out.last_hidden_state[0, 0].tolist()
