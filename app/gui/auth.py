"""Email/password authentication for the GUI.

SQLite user store with salted password hashes (werkzeug), Flask
session-based login. No personal data beyond the email is stored.
"""
import sqlite3
from functools import wraps
from pathlib import Path

from flask import Blueprint, flash, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

import config

DB_PATH = Path(getattr(config, "AUTH_DB", config.BASE_DIR / "data" / "users.db"))

bp = Blueprint("auth", __name__)


def _db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute(
        "CREATE TABLE IF NOT EXISTS users ("
        " id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " email TEXT UNIQUE NOT NULL,"
        " password_hash TEXT NOT NULL,"
        " created_at TEXT DEFAULT CURRENT_TIMESTAMP)"
    )
    return con


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_email"):
            return redirect(url_for("auth.login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


@bp.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm", "")
        if "@" not in email or "." not in email.split("@")[-1]:
            flash("Невалиден имейл адрес.")
        elif len(password) < 8:
            flash("Паролата трябва да е поне 8 символа.")
        elif password != confirm:
            flash("Паролите не съвпадат.")
        else:
            con = _db()
            try:
                con.execute(
                    "INSERT INTO users (email, password_hash) VALUES (?, ?)",
                    (email, generate_password_hash(password)),
                )
                con.commit()
                session["user_email"] = email
                return redirect(url_for("index"))
            except sqlite3.IntegrityError:
                flash("Този имейл вече е регистриран.")
            finally:
                con.close()
    return render_template("register.html")


@bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        con = _db()
        row = con.execute(
            "SELECT password_hash FROM users WHERE email = ?", (email,)
        ).fetchone()
        con.close()
        if row and check_password_hash(row[0], password):
            session["user_email"] = email
            nxt = request.args.get("next") or url_for("index")
            return redirect(nxt)
        flash("Грешен имейл или парола.")
    return render_template("login.html")


@bp.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("auth.login"))
