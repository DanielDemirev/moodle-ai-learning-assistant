"""Shared analysis service used by both the GUI and the MCP server.

Loads the Moodle log once, builds the weekly feature table, and answers
analysis/recommendation queries about individual students.
"""
import pandas as pd

import config
from app.classifier.roberta_classifier import ArchetypeClassifier
from app.extraction.log_parser import load_logs
from app.features.weekly_features import weekly_features
from app.recommender.llm_recommender import ollama_available, recommend


class AnalysisService:
    def __init__(self, log_path=None):
        self.log_path = str(log_path or config.DEFAULT_LOG_FILE)
        self.events = load_logs(self.log_path)
        self.features = weekly_features(self.events)
        self.classifier = ArchetypeClassifier()
        self.n_weeks = int(self.features["week"].max()) + 1

    # ---------- catalogue ----------
    def course_summary(self) -> dict:
        return {
            "log_file": self.log_path,
            "events": int(len(self.events)),
            "students": int(self.events["user_id"].nunique()),
            "weeks": self.n_weeks,
            "from": str(self.events["ts"].min()),
            "to": str(self.events["ts"].max()),
            "classifier_backend": self.classifier.backend,
            "llm_available": ollama_available(),
        }

    def list_students(self) -> list[dict]:
        out = []
        for uid, u in self.features.groupby("user_id"):
            cls = self.analyse_student(uid)
            out.append(
                {
                    "user_id": uid,
                    "total_events": int(u["total_events"].sum()),
                    "active_weeks": int((u["total_events"] > 0).sum()),
                    "archetype": cls["archetype"],
                    "confidence": cls["confidence"],
                }
            )
        return sorted(out, key=lambda r: -r["total_events"])

    # ---------- analysis ----------
    def _window(self, user_id: str, week: int | None) -> pd.DataFrame:
        u = self.features[self.features["user_id"] == str(user_id)].sort_values("week")
        if u.empty:
            raise KeyError(f"Unknown student id: {user_id}")
        if week is None:
            # last window with any activity, else the final window
            active = u[u["total_events"] > 0]
            week = int(active["week"].max()) if len(active) else int(u["week"].max())
        w = config.ROLLING_WINDOW_WEEKS
        window = u[u["week"] <= week].tail(w)
        if window.empty:
            window = u.head(w)
        return window

    def analyse_student(self, user_id: str, week: int | None = None) -> dict:
        window = self._window(user_id, week)
        result = self.classifier.classify(window)
        result["user_id"] = str(user_id)
        result["week"] = int(window["week"].iloc[-1])
        return result

    def student_weekly_table(self, user_id: str) -> list[dict]:
        u = self.features[self.features["user_id"] == str(user_id)].sort_values("week")
        return u.to_dict("records")

    def recommend_for_student(
        self, user_id: str, week: int | None = None, lang: str | None = None
    ) -> dict:
        classification = self.analyse_student(user_id, week)
        rec = recommend(classification, lang)
        return {"classification": classification, "recommendation": rec}
