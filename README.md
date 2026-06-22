# Moodle AI Learning Assistant

Implementation of the system designed in the literature review (Chapter 1):
a domain-oriented AI learning assistant that extracts Moodle activity logs,
classifies weekly behavioural archetypes with RoBERTa, generates personalised
recommendations with a self-hosted open-source LLM, and exposes the analysis
layer through the Model Context Protocol (MCP).

## Architecture (review §7.3)

```
Moodle log (xlsx/csv)
   │  app/extraction/log_parser.py      ← log extraction
   ▼
Weekly features per student             ← 5 feature families (§3.1)
   │  app/features/weekly_features.py
   ▼
Archetype classification                ← consistent / declining / crammer / disengaged
   │  app/classifier/  (XLM-RoBERTa, tabular serialization §4.2;
   │                    heuristic bootstrap + runtime fallback)
   ▼
Recommendation generation               ← Ollama + qwen2.5 (§5), template fallback
   │  app/recommender/
   ▼
Interfaces:  Web GUI (Flask, login/register)  +  MCP server (read-only, §6.2)
```

## Setup

```
pip install -r requirements.txt
```

Place a Moodle log export in `data/` (default:
`data/Logs_Course A_StudentsActivities.xlsx`, configurable in `config.py`).
Expected columns: Time, Event context, Component, Event name, Description.

## Run the GUI

```
python run_gui.py        # → http://127.0.0.1:5000
```

First visit: register with email + password (stored hashed in `data/users.db`).
Dashboard: course summary, all students with their archetype.
Student page: weekly activity chart, feature table, recommendation button
(Bulgarian/English).

## Run the MCP server

```
python run_mcp_server.py
```

Or register it in an MCP client (e.g. Claude Desktop, `claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "moodle-assistant": {
      "command": "python",
      "args": ["run_mcp_server.py"],
      "cwd": "C:\\Users\\danie\\Documents\\main"
    }
  }
}
```

Tools: `list_students`, `analyse_student`, `recommend_student`,
`student_weekly_activity`. Resources: `moodle://course/summary`,
`moodle://catalogue`, `moodle://course/archetypes`. All read-only.

## RoBERTa classification

What RoBERTa classifies here (review §3.2, §4.2): each student's rolling
4-week window of serialized log features into one of four engagement
archetypes — **consistent**, **declining**, **crammer**, **disengaged**.
(Other classifications the encoder supports — pass/fail prediction,
at-risk detection — are discussed in the review; the archetype task was
chosen because recommendations conditioned on it are actionable.)

Out of the box the app uses the heuristic bootstrap classifier. To
fine-tune XLM-RoBERTa on bootstrap labels, double-click **`train_roberta.bat`**
(or run the commands below). The training set is 2578 balanced windows
serialized from the course log.

```
pip install torch transformers datasets scikit-learn
python -m app.classifier.train_roberta
```

When real course outcomes (grades) become available, replace the bootstrap
labels in `build_dataset` with outcome-derived labels and retrain (§4.3 of
the review on label scarcity).

The fine-tuned model is saved to `models/roberta-archetype/` and picked up
automatically on the next start (the GUI header shows backend `roberta`).

## LLM recommendations

Install [Ollama](https://ollama.com), then:

```
ollama pull qwen2.5:7b
```

When Ollama is running, recommendations are LLM-generated and grounded in
the classified archetype and behavioural evidence. Output language is
validated automatically (Bulgarian/English); wrong-language answers are
retried and ultimately fall back to templates. Without Ollama the app uses
archetype-conditioned templates.

## Live Moodle connection (when you get your account)

Fill in `MOODLE_URL`, `MOODLE_USERNAME` and `MOODLE_COURSE_ID` in
`config.py`, then:

```
python -m app.extraction.moodle_api --url https://your.moodle.bg --username YOU --courses
python -m app.extraction.moodle_api --url https://your.moodle.bg --username YOU --course-id 130 --download
```

The first command lists your courses (web-service token API). The second
downloads the course log CSV into `data/` — same format the pipeline
already consumes. Note: course-level log export requires a teacher/manager
role in the course; the password is prompted and never stored.

## Privacy

Only pseudonymous Moodle user ids are processed. The LLM receives the
archetype, confidence and aggregate weekly statistics — never names, emails
or IPs (review §3.3).
