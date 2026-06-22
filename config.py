"""Central configuration for the Moodle AI Learning Assistant."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
DEFAULT_LOG_FILE = DATA_DIR / "Logs_Course A_StudentsActivities.xlsx"

SESSION_GAP_MINUTES = 30
ROLLING_WINDOW_WEEKS = 4

ARCHETYPES = ["consistent", "declining", "crammer", "disengaged"]

ROBERTA_BASE_MODEL = "xlm-roberta-base"
ROBERTA_MODEL_DIR = BASE_DIR / "models" / "roberta-archetype"
MAX_SEQ_LENGTH = 128

OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "s_emanuilov/BgGPT-v1.0:9b"        # BgGPT handles both BG and EN
OLLAMA_MODEL_BG = "s_emanuilov/BgGPT-v1.0:9b"     # Bulgarian-first (INSAIT BgGPT)
OLLAMA_TIMEOUT = 120
RECOMMENDATION_LANGUAGE = "bg"

GUI_HOST = "127.0.0.1"
GUI_PORT = 5000
AUTH_DB = DATA_DIR / "users.db"

MOODLE_URL = ""
MOODLE_USERNAME = ""
MOODLE_COURSE_ID = 0
