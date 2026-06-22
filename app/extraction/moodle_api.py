"""Live Moodle connector — for when a Moodle account is available.

Two access paths, matching what standard Moodle installations expose:

1. Web-service token API (login/token.php + REST). Used to verify the
   account, list the user's courses and read site info. Requires the
   institution to have web services enabled (most do, for the mobile app:
   service=moodle_mobile_app).

2. Log export via the web session (report/log/index.php?download=csv).
   Moodle has no standard web-service function for raw logstore events,
   so the connector logs in like a browser and downloads the same CSV
   export an instructor downloads manually. Course-level log export
   requires a teacher/manager role in the course.

Downloaded logs are saved into data/ in exactly the format the rest of
the pipeline consumes (Time, Event context, Component, Event name,
Description), so nothing else changes.

Usage (CLI):
    python -m app.extraction.moodle_api --url https://moodle.tu-sofia.bg \
        --username YOUR_USER --courses          # list your courses
    python -m app.extraction.moodle_api --url ... --username ... \
        --course-id 130 --download              # fetch course log to data/
(password is prompted, never stored)
"""
import argparse
import getpass
import re
import sys
from pathlib import Path

import requests

import config


class MoodleError(RuntimeError):
    pass


class MoodleClient:
    def __init__(self, base_url: str, username: str, password: str):
        self.base_url = base_url.rstrip("/")
        self.username = username
        self.password = password
        self.token: str | None = None
        self.session = requests.Session()

    # ---------- path 1: web-service token API ----------
    def get_token(self, service: str = "moodle_mobile_app") -> str:
        r = self.session.post(
            f"{self.base_url}/login/token.php",
            data={"username": self.username, "password": self.password,
                  "service": service},
            timeout=30,
        )
        data = r.json()
        if "token" not in data:
            raise MoodleError(data.get("error", "Token request failed"))
        self.token = data["token"]
        return self.token

    def ws(self, function: str, **params) -> dict | list:
        if not self.token:
            self.get_token()
        r = self.session.post(
            f"{self.base_url}/webservice/rest/server.php",
            data={"wstoken": self.token, "wsfunction": function,
                  "moodlewsrestformat": "json", **params},
            timeout=30,
        )
        data = r.json()
        if isinstance(data, dict) and data.get("exception"):
            raise MoodleError(f"{function}: {data.get('message')}")
        return data

    def site_info(self) -> dict:
        return self.ws("core_webservice_get_site_info")

    def my_courses(self) -> list[dict]:
        info = self.site_info()
        return self.ws("core_enrol_get_users_courses", userid=info["userid"])

    # ---------- path 2: web session log export ----------
    def _web_login(self):
        r = self.session.get(f"{self.base_url}/login/index.php", timeout=30)
        m = re.search(r'name="logintoken" value="(\w+)"', r.text)
        logintoken = m.group(1) if m else ""
        r = self.session.post(
            f"{self.base_url}/login/index.php",
            data={"username": self.username, "password": self.password,
                  "logintoken": logintoken},
            timeout=30,
        )
        if "login/index.php" in r.url and "testsession" not in r.url:
            raise MoodleError("Web login failed — check credentials.")

    def download_course_log(self, course_id: int, out_dir: Path | None = None) -> Path:
        """Download the full course log as CSV into data/."""
        self._web_login()
        out_dir = Path(out_dir or config.DATA_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        r = self.session.get(
            f"{self.base_url}/report/log/index.php",
            params={
                "id": course_id, "chooselog": 1, "logreader": "logstore_standard",
                "modid": 0, "user": 0, "date": 0, "edulevel": -1,
                "download": "csv",
            },
            timeout=300,
        )
        ctype = r.headers.get("Content-Type", "")
        if r.status_code != 200 or "html" in ctype:
            raise MoodleError(
                "Log export refused — the account likely lacks a teacher/"
                "manager role in this course, or the report is disabled."
            )
        out = out_dir / f"moodle_course_{course_id}_log.csv"
        out.write_bytes(r.content)
        return out


def main():
    p = argparse.ArgumentParser(description="Live Moodle log connector")
    p.add_argument("--url", required=True, help="Moodle base URL")
    p.add_argument("--username", required=True)
    p.add_argument("--courses", action="store_true", help="list my courses")
    p.add_argument("--course-id", type=int, help="course id for --download")
    p.add_argument("--download", action="store_true", help="download course log")
    args = p.parse_args()

    password = getpass.getpass("Moodle password: ")
    client = MoodleClient(args.url, args.username, password)

    if args.courses:
        try:
            for c in client.my_courses():
                print(f"  [{c['id']}] {c.get('fullname', '')}")
        except MoodleError as e:
            print(f"Web-service API unavailable ({e}).", file=sys.stderr)
            sys.exit(1)
    if args.download:
        if not args.course_id:
            p.error("--download requires --course-id")
        path = client.download_course_log(args.course_id)
        print(f"Saved: {path}")
        print("Point config.DEFAULT_LOG_FILE to it (or replace the file in data/).")


if __name__ == "__main__":
    main()
