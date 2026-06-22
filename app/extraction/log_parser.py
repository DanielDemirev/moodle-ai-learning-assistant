"""Moodle activity-log extraction.

Parses standard Moodle log exports (xlsx or csv) with columns:
Time, Event context, Component, Event name, Description.
User and course ids are extracted from the Description field
(the export does not carry them as separate columns).
"""
import re
from pathlib import Path

import pandas as pd

_UID_RE = re.compile(r"user with id '(-?\d+)'")
_COURSE_RE = re.compile(r"course with id '(\d+)'")

# events that are administrative noise, not learning behaviour
_EXCLUDED_EVENTS = {"Role assigned", "Role unassigned", "User list viewed"}


def load_logs(path: str | Path) -> pd.DataFrame:
    """Load a Moodle log export and return a normalised event table.

    Returns a DataFrame with columns:
    ts (datetime), user_id (str), course_id (str|None),
    component, event, context, description
    """
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    df = df.rename(
        columns={
            "Time": "time",
            "Event context": "context",
            "Component": "component",
            "Event name": "event",
            "Description": "description",
        }
    )

    df["ts"] = pd.to_datetime(df["time"], format="%d/%m/%y, %H:%M", errors="coerce")
    bad = df["ts"].isna()
    if bad.any():  # fall back to flexible parsing for other export locales
        df.loc[bad, "ts"] = pd.to_datetime(df.loc[bad, "time"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["ts"])

    df["user_id"] = df["description"].str.extract(_UID_RE)
    df["course_id"] = df["description"].str.extract(_COURSE_RE)
    df = df.dropna(subset=["user_id"])
    df = df[~df["event"].isin(_EXCLUDED_EVENTS)]
    df = df[df["user_id"].astype(int) > 0]  # -1/-10 are guests/system

    df = df.sort_values("ts").reset_index(drop=True)
    return df[["ts", "user_id", "course_id", "component", "event", "context", "description"]]


def course_weeks(df: pd.DataFrame) -> pd.Series:
    """Assign a 0-based course week index to every event (7-day bins from first event)."""
    start = df["ts"].min().normalize()
    return ((df["ts"] - start).dt.days // 7).astype(int)
