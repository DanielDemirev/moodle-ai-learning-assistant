"""Web GUI for the Moodle AI Learning Assistant (Flask)."""
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from flask import Flask, jsonify, render_template, request, session  # noqa: E402

import config  # noqa: E402
from app.gui.auth import bp as auth_bp, login_required  # noqa: E402
from app.service import AnalysisService  # noqa: E402

app = Flask(__name__)


def _secret_key() -> str:
    key_file = config.BASE_DIR / "data" / ".secret_key"
    key_file.parent.mkdir(parents=True, exist_ok=True)
    if not key_file.exists():
        key_file.write_text(secrets.token_hex(32))
    return key_file.read_text().strip()


app.secret_key = _secret_key()
app.register_blueprint(auth_bp)
_service = None


def service() -> AnalysisService:
    global _service
    if _service is None:
        _service = AnalysisService()
    return _service


@app.context_processor
def inject_user():
    return {"user_email": session.get("user_email")}


def _trimmed_view(weekly: list[dict], min_gap: int = 3):
    """Trim leading/trailing inactive weeks and compress long inactive
    runs into gap markers. Returns (rows, active_weeks, total_weeks)."""
    nz = [w["week"] for w in weekly if w["total_events"] > 0]
    if not nz:
        return [], 0, len(weekly)
    lo, hi = min(nz), max(nz)
    span = [w for w in weekly if lo <= w["week"] <= hi]

    rows, i = [], 0
    while i < len(span):
        if span[i]["total_events"] > 0:
            rows.append({"type": "week", **span[i]})
            i += 1
        else:
            j = i
            while j < len(span) and span[j]["total_events"] == 0:
                j += 1
            n = j - i
            if n >= min_gap:
                rows.append({"type": "gap", "from": span[i]["week"],
                             "to": span[j - 1]["week"], "n": n})
            else:
                for k in range(i, j):
                    rows.append({"type": "week", **span[k]})
            i = j
    return rows, len(nz), len(weekly)


@app.route("/")
@login_required
def index():
    s = service()
    return render_template(
        "index.html",
        summary=s.course_summary(),
        students=s.list_students(),
        archetypes=config.ARCHETYPES,
    )


@app.route("/student/<student_id>")
@login_required
def student(student_id):
    s = service()
    weekly = s.student_weekly_table(student_id)
    rows, active_weeks, total_weeks = _trimmed_view(weekly)
    chart = [r for r in rows if r["type"] == "week"]
    max_events = max((r["total_events"] for r in chart), default=1) or 1
    return render_template(
        "student.html",
        student_id=student_id,
        classification=s.analyse_student(student_id),
        rows=rows,
        chart=chart,
        max_events=max_events,
        active_weeks=active_weeks,
        total_weeks=total_weeks,
    )


@app.route("/api/recommend/<student_id>")
@login_required
def api_recommend(student_id):
    lang = request.args.get("lang", config.RECOMMENDATION_LANGUAGE)
    week = request.args.get("week", type=int)
    try:
        return jsonify(service().recommend_for_student(student_id, week, lang))
    except KeyError as e:
        return jsonify({"error": str(e)}), 404


@app.route("/api/summary")
@login_required
def api_summary():
    return jsonify(service().course_summary())


def main():
    print(f"Moodle AI Learning Assistant GUI: http://{config.GUI_HOST}:{config.GUI_PORT}")
    app.run(host=config.GUI_HOST, port=config.GUI_PORT, debug=False)


if __name__ == "__main__":
    main()
