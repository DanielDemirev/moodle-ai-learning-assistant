"""Per-student-per-week feature extraction.

Implements the five classical feature families from the literature
review (§3.1, Hussain et al.): raw counts, temporal, interaction,
assessment and trajectory features, aggregated per week to respect
the 512-token encoder limit (§4.3).
"""
import pandas as pd

import config
from app.extraction.log_parser import course_weeks

_INTERACTION = {"Forum", "Wiki"}
_ASSESSMENT = {"Assignment", "File submissions", "Submission comments", "Quiz"}


def _sessions(ts: pd.Series) -> pd.DataFrame:
    """Split a sorted timestamp series into sessions by inactivity gap."""
    gap = pd.Timedelta(minutes=config.SESSION_GAP_MINUTES)
    new = (ts.diff() > gap) | ts.diff().isna()
    sid = new.cumsum()
    g = ts.groupby(sid)
    return pd.DataFrame({"start": g.min(), "end": g.max()})


def weekly_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the student x week feature table.

    Every (user_id, week) combination in the course span is present,
    zero-filled where the student was inactive.
    """
    df = df.copy()
    df["week"] = course_weeks(df)
    n_weeks = int(df["week"].max()) + 1
    users = sorted(df["user_id"].unique(), key=int)

    rows = []
    for uid, u in df.groupby("user_id"):
        for week in range(n_weeks):
            w = u[u["week"] == week]
            if len(w) == 0:
                rows.append(_empty_row(uid, week))
                continue
            sess = _sessions(w["ts"].sort_values().reset_index(drop=True))
            dur = (sess["end"] - sess["start"]).dt.total_seconds() / 60
            day_counts = w["ts"].dt.date.value_counts()
            rows.append(
                {
                    "user_id": uid,
                    "week": week,
                    # raw counts
                    "total_events": len(w),
                    "course_views": int((w["event"] == "Course viewed").sum()),
                    "module_views": int((w["event"] == "Course module viewed").sum()),
                    "distinct_resources": int(w["context"].nunique()),
                    # temporal
                    "active_days": int(w["ts"].dt.date.nunique()),
                    "n_sessions": int(len(sess)),
                    "avg_session_minutes": round(float(dur.mean()), 1),
                    "max_day_share": round(float(day_counts.max() / len(w)), 2),
                    # interaction
                    "forum_events": int(w["component"].isin({"Forum"}).sum()),
                    "wiki_events": int(w["component"].isin({"Wiki"}).sum()),
                    "wiki_edits": int((w["event"] == "Wiki page updated").sum()),
                    # assessment
                    "assignment_events": int(w["component"].isin(_ASSESSMENT).sum()),
                    "submissions": int(
                        w["event"]
                        .isin({"A submission has been submitted.", "Submission created."})
                        .sum()
                    ),
                }
            )

    feat = pd.DataFrame(rows).sort_values(["user_id", "week"]).reset_index(drop=True)

    # trajectory features (change over time)
    g = feat.groupby("user_id")["total_events"]
    feat["prev_week_events"] = g.shift(1).fillna(0).astype(int)
    feat["events_delta"] = feat["total_events"] - feat["prev_week_events"]
    personal_mean = g.transform("mean")
    feat["rel_to_personal_mean"] = (
        (feat["total_events"] / personal_mean.replace(0, 1)).round(2)
    )
    return feat


def _empty_row(uid: str, week: int) -> dict:
    return {
        "user_id": uid, "week": week,
        "total_events": 0, "course_views": 0, "module_views": 0,
        "distinct_resources": 0, "active_days": 0, "n_sessions": 0,
        "avg_session_minutes": 0.0, "max_day_share": 0.0,
        "forum_events": 0, "wiki_events": 0, "wiki_edits": 0,
        "assignment_events": 0, "submissions": 0,
    }


FEATURE_COLUMNS = [
    "total_events", "course_views", "module_views", "distinct_resources",
    "active_days", "n_sessions", "avg_session_minutes", "max_day_share",
    "forum_events", "wiki_events", "wiki_edits",
    "assignment_events", "submissions",
    "prev_week_events", "events_delta", "rel_to_personal_mean",
]
