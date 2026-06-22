"""Heuristic bootstrap classifier for behavioural archetypes.

Implements the 4-class scheme adopted in the review (§3.2):
consistent, declining, crammer, disengaged — evaluated over a rolling
window of weeks (Cocea & Weibelzahl: engagement signals decay over
short horizons). These labels bootstrap RoBERTa fine-tuning and serve
as the runtime fallback when no fine-tuned model is available.
"""
import pandas as pd

import config


def classify_window(window: pd.DataFrame) -> tuple[str, float, dict]:
    """Classify one student's rolling window of weekly feature rows.

    Returns (archetype, confidence, evidence).
    """
    window = window.sort_values("week")
    events = window["total_events"]
    total = int(events.sum())
    weeks_active = int((events > 0).sum())
    n = len(window)

    evidence = {
        "window_weeks": [int(w) for w in window["week"]],
        "events_per_week": [int(e) for e in events],
        "active_days_per_week": [int(d) for d in window["active_days"]],
        "total_events": total,
    }

    # disengaged: minimal interaction overall
    if total <= 2 * n or weeks_active <= n // 4:
        conf = 0.9 if total == 0 else 0.75
        return "disengaged", conf, evidence

    # crammer: long inactive periods + concentrated bursts
    burst_weeks = window[window["total_events"] > 0]
    high_concentration = (burst_weeks["max_day_share"] >= 0.7).mean() if len(burst_weeks) else 0
    few_days = (burst_weeks["active_days"] <= 2).mean() if len(burst_weeks) else 0
    if weeks_active <= max(1, n // 2) and (high_concentration >= 0.5 or few_days >= 0.5):
        evidence["max_day_share"] = [float(s) for s in window["max_day_share"]]
        return "crammer", 0.7 + 0.2 * float(high_concentration), evidence

    # declining: clear negative trend across the window
    if n >= 3:
        x = pd.Series(range(n), dtype=float)
        y = events.reset_index(drop=True).astype(float)
        slope = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
        mean = y.mean() if y.mean() > 0 else 1.0
        rel_slope = slope / mean
        evidence["trend_slope_per_week"] = round(float(slope), 2)
        if rel_slope < -0.25 and y.iloc[-1] < y.iloc[0]:
            return "declining", min(0.9, 0.6 + abs(rel_slope) / 2), evidence

    # consistent: regular weekly engagement
    regularity = weeks_active / n
    return "consistent", 0.55 + 0.4 * regularity, evidence


def label_all(feat: pd.DataFrame) -> pd.DataFrame:
    """Produce a bootstrap label for every (user, window-end-week)."""
    w = config.ROLLING_WINDOW_WEEKS
    out = []
    for uid, u in feat.groupby("user_id"):
        u = u.sort_values("week")
        for end in range(w - 1, len(u)):
            window = u.iloc[end - w + 1 : end + 1]
            label, conf, _ = classify_window(window)
            out.append({"user_id": uid, "week": int(window["week"].iloc[-1]),
                        "label": label, "confidence": round(conf, 2)})
    return pd.DataFrame(out)
