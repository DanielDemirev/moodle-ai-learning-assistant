"""MCP server exposing the Moodle analysis layer (review §6).

Read-only by design (review §6.2): the server exposes analytical tools
and resources, never write/destructive operations. Transport is
JSON-RPC 2.0 over stdio via the official `mcp` SDK (FastMCP).

Register in an MCP client (e.g. Claude Desktop) as:
    command: python
    args: ["-m", "app.mcp_server.server"]
    cwd:  <project root>
"""
import json
import sys
from pathlib import Path

# allow `python app/mcp_server/server.py` as well as `-m` execution
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mcp.server.fastmcp import FastMCP  # noqa: E402

import config  # noqa: E402
from app.service import AnalysisService  # noqa: E402

mcp = FastMCP("moodle-learning-assistant")
_service: AnalysisService | None = None


def service() -> AnalysisService:
    global _service
    if _service is None:
        _service = AnalysisService()
    return _service


# ---------- tools ----------
@mcp.tool()
def list_students() -> str:
    """List all students in the course with activity totals and current
    behavioural archetype (pseudonymous Moodle ids only)."""
    return json.dumps(service().list_students(), ensure_ascii=False)


@mcp.tool()
def analyse_student(student_id: str, week: int | None = None) -> str:
    """Return the encoder-derived behavioural archetype for a student,
    with confidence and supporting evidence from the activity log.
    `week` selects the end of the rolling analysis window (default:
    the student's last active week)."""
    return json.dumps(service().analyse_student(student_id, week), ensure_ascii=False)


@mcp.tool()
def recommend_student(student_id: str, week: int | None = None, lang: str = "bg") -> str:
    """Generate a personalised, archetype-conditioned study-behaviour
    recommendation for a student (LLM-generated via Ollama when
    available, template-based otherwise). lang: 'bg' or 'en'."""
    return json.dumps(
        service().recommend_for_student(student_id, week, lang), ensure_ascii=False
    )


@mcp.tool()
def student_weekly_activity(student_id: str) -> str:
    """Return the full per-week feature table for a student (raw counts,
    temporal, interaction, assessment and trajectory features)."""
    return json.dumps(service().student_weekly_table(student_id), ensure_ascii=False)


# ---------- resources ----------
@mcp.resource("moodle://course/summary")
def course_summary() -> str:
    """Course-level summary of the loaded Moodle log."""
    return json.dumps(service().course_summary(), ensure_ascii=False)


@mcp.resource("moodle://catalogue")
def catalogue() -> str:
    """Catalogue of available course logs and their time windows (§6.2)."""
    import pandas as pd

    items = []
    for f in sorted(config.DATA_DIR.glob("*.xlsx")) + sorted(config.DATA_DIR.glob("*.csv")):
        try:
            from app.extraction.log_parser import load_logs

            df = load_logs(f)
            items.append(
                {
                    "file": f.name,
                    "events": int(len(df)),
                    "students": int(df["user_id"].nunique()),
                    "from": str(df["ts"].min()),
                    "to": str(df["ts"].max()),
                    "weeks": int(((df["ts"].max() - df["ts"].min()).days // 7) + 1),
                    "active": str(f) == str(config.DEFAULT_LOG_FILE),
                }
            )
        except Exception as e:
            items.append({"file": f.name, "error": str(e)})
    return json.dumps(items, ensure_ascii=False)


@mcp.resource("moodle://course/archetypes")
def archetype_scheme() -> str:
    """The 4-class behavioural archetype scheme used by the classifier."""
    return json.dumps(
        {
            "archetypes": config.ARCHETYPES,
            "window_weeks": config.ROLLING_WINDOW_WEEKS,
            "description": "4-class scheme (consistent, declining, crammer, "
            "disengaged) adopted from the learning-analytics literature.",
        }
    )


if __name__ == "__main__":
    mcp.run()  # stdio transport
