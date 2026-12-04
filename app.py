"""VAANI (formerly SpeechBridge) web app: speech-to-text, dysarthria detection + severity, speech-data contribution with rewards, practice game."""
import json
import os
import re
import secrets
import sqlite3
import uuid
from functools import cache
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf
from flask import Flask, jsonify, request, send_from_directory, session
from werkzeug.security import check_password_hash, generate_password_hash

import languages
from speech_features import SR, features, load

ROOT = Path(__file__).parent
DB_PATH = Path(os.environ.get("SPEECHBRIDGE_DB", ROOT / "data" / "app.db"))
CONTRIB_DIR = DB_PATH.parent / "contributions"
POINTS_PER_CLIP = 10
POINTS_PER_COUPON = 50
USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{3,32}$")
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]+\.[^@\s]+$")
GENDERS = {"female", "male", "non_binary", "self_describe", "prefer_not"}
AGE_GROUPS = {"18-24", "25-34", "35-44", "45-54", "55-64", "65+"}
SELF_SEVERITIES = {"none", "mild", "moderate", "severe", "varies", "unsure"}
# "Yes, dysarthria" only above this averaged detector score (owner's choice). From train.py's table, averaging
# 3 recordings: no healthy speaker flagged, but only ~28% of dysarthric speakers caught (none of the mild ones).
SIGNS_ABOVE = 0.8
MAX_CLIPS = 3
MAX_TEXT = 500
# Whisper size. eval_asr.py on UA-Speech words: tiny 18%, base 25%, small 30%, large-v3-turbo 34% correct;
# large-v3-turbo is the default (owner's choice): best measured accuracy, ~2.5x slower than small on CPU.
ASR_MODEL = os.environ.get("SPEECHBRIDGE_ASR", "large-v3-turbo")

app = Flask(__name__, static_folder="static")
app.json.sort_keys = False  # keep the registry's category order
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB per upload
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")


def secret_key():
    """Signs the login cookie; kept in a file so logins survive a restart."""
    if os.environ.get("SPEECHBRIDGE_SECRET"):
        return os.environ["SPEECHBRIDGE_SECRET"]
    f = DB_PATH.parent / "secret_key"
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        f.write_text(secrets.token_hex(32))
        f.chmod(0o600)
    return f.read_text().strip()


app.secret_key = secret_key()
model = joblib.load(ROOT / "model.joblib")


def db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.executescript("""
        CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, points INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS clips (id TEXT PRIMARY KEY, user TEXT, prompt TEXT, severity TEXT,
                                          created TEXT DEFAULT CURRENT_TIMESTAMP, text TEXT);
        CREATE TABLE IF NOT EXISTS coupons (code TEXT PRIMARY KEY, user TEXT, value TEXT,
                                            created TEXT DEFAULT CURRENT_TIMESTAMP);
    """)
    if "text" not in {r[1] for r in con.execute("PRAGMA table_info(clips)")}:  # databases made before the text box
        con.execute("ALTER TABLE clips ADD COLUMN text TEXT")
    if "password_hash" not in {r[1] for r in con.execute("PRAGMA table_info(users)")}:  # databases made before login
        con.execute("ALTER TABLE users ADD COLUMN password_hash TEXT")
    have = {r[1] for r in con.execute("PRAGMA table_info(clips)")}
    for col in ("language", "script", "dialect", "category", "auto_text", "consent", "email", "gender", "age_group", "self_severity"):  # Voice Lab; old rows stay NULL = unknown
        if col not in have:
            con.execute(f"ALTER TABLE clips ADD COLUMN {col} TEXT")
    return con


def read_audio(f):
    """Decode one uploaded WAV; raises ValueError with a user-facing message."""
    if not f:
        raise ValueError("No audio uploaded.")
    try:
        y = load(f.stream)
    except Exception:
        raise ValueError("Could not read audio. Please upload a WAV recording.")
    dur = len(y) / SR
    if dur < 0.3:
        raise ValueError("Recording is too short or silent. Please speak clearly and try again.")
    if dur > 30:
        raise ValueError("Recording is longer than 30 seconds.")
    return y


def predict(ys):
    """Average the scores over one or more recordings of the same person."""
    x = [features(y) for y in ys]
    det, sev = model["detect"], model["severity"]
    p_dys = float(det.predict_proba(x)[:, list(det.classes_).index(True)].mean())
    dysarthric = p_dys > SIGNS_ABOVE
    sev_p = sev.predict_proba(x).mean(0)
    # the score itself is never sent: the page shows only yes/no and the severity
    return {"dysarthric": dysarthric, "severity": str(sev.classes_[sev_p.argmax()]) if dysarthric else "none", "clips": len(ys)}

@cache
def asr():
    from faster_whisper import WhisperModel  # loaded on first use: the app and tests start without it
    return WhisperModel(ASR_MODEL, device="cpu", compute_type="int8", cpu_threads=min(16, os.cpu_count() or 4))


def language(capability, default="en-IN"):
    """The request's language, checked against the registry; unsupported processing is a 422 not_supported."""
    code = (request.values.get("language") or default).strip()
    lang = languages.BY_CODE.get(code)
    if not lang:
        raise ValueError("Unknown language.")
    if capability and not lang[capability]:
        raise NotSupported(f"This is not available for {lang['name']} yet. You can still record and type a transcript in the Voice Lab.")
    return lang


def transcribe(y):
    segs, _ = asr().transcribe(y, language="en", beam_size=5, condition_on_previous_text=False)
    return " ".join(s.text for s in segs).strip()


def user_summary(con, name):
    row = con.execute("SELECT points FROM users WHERE name=?", (name,)).fetchone()
    coupons = [dict(r) for r in con.execute(
        "SELECT code, value, created FROM coupons WHERE user=? ORDER BY created DESC", (name,))]
    clips = con.execute("SELECT COUNT(*) FROM clips WHERE user=?", (name,)).fetchone()[0]
    return {"user": name, "points": row["points"] if row else 0, "clips": clips, "coupons": coupons,
            "next_coupon_in": POINTS_PER_COUPON - (row["points"] if row else 0) % POINTS_PER_COUPON}


class AuthError(Exception):
    pass


class NotSupported(Exception):
    pass


@app.errorhandler(NotSupported)
def not_supported(e):
    return jsonify(error=str(e), status="not_supported"), 422


def current_user():
    if "user" not in session:
        raise AuthError("Log in first.")
    return session["user"]


def credentials():
    data = request.get_json(silent=True) or request.form
    name, password = str(data.get("user", "")), str(data.get("password", ""))
    if not USERNAME_RE.match(name):
        raise ValueError("Username must be 3-32 letters, digits or underscores.")
    if not 8 <= len(password) <= 128:
        raise ValueError("Password must be 8 to 128 characters.")
    return name, password


def log_in(name):
    session.clear()  # a fresh session on every login
    session["user"] = name
    return jsonify(user=name)


@app.errorhandler(AuthError)
def unauthorized(e):
    return jsonify(error=str(e)), 401


@app.errorhandler(ValueError)
def bad_request(e):
    return jsonify(error=str(e)), 400


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="File too large (max 10 MB)."), 413


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.post("/api/analyze")
def analyze():
    language("screening_enabled")
    files = request.files.getlist("audio")
    if not files:
        raise ValueError("No audio uploaded.")
    if len(files) > MAX_CLIPS:
        raise ValueError(f"Send at most {MAX_CLIPS} recordings.")
    return jsonify(predict([read_audio(f) for f in files]))


@app.post("/api/transcribe")
def transcribe_route():
    lang = language("automatic_transcription_enabled")
    return jsonify(text=transcribe(read_audio(request.files.get("audio"))), language=lang["code"], model=f"Whisper {ASR_MODEL}")


@app.get("/api/languages")
def list_languages():
    return jsonify(languages=languages.LANGUAGES, categories=languages.CATEGORIES)


@app.get("/api/prompts")
def list_prompts():
    lang = language(None)
    script, category = request.args.get("script", ""), request.args.get("category", "")
    if script not in {s["code"] for s in lang["scripts"]} or category not in languages.CATEGORIES:
        raise ValueError("Choose a script and category for this language.")
    return jsonify(languages.prompts(lang["code"], script, category))


@app.post("/api/register")
def register():
    name, password = credentials()
    con = db()
    try:
        with con:
            row = con.execute("SELECT password_hash FROM users WHERE name=?", (name,)).fetchone()
            if row and row["password_hash"]:
                raise ValueError("That username is taken.")
            # a username from before login existed has no password yet: the first to register claims it
            con.execute("INSERT INTO users(name, password_hash) VALUES (?, ?) ON CONFLICT(name) DO UPDATE SET password_hash=excluded.password_hash",
                        (name, generate_password_hash(password)))
    finally:
        con.close()
    return log_in(name)


@app.post("/api/login")
def login():
    name, password = credentials()
    con = db()
    try:
        row = con.execute("SELECT password_hash FROM users WHERE name=?", (name,)).fetchone()
    finally:
        con.close()
    if not (row and row["password_hash"] and check_password_hash(row["password_hash"], password)):
        raise AuthError("Wrong username or password.")
    return log_in(name)


@app.post("/api/logout")
def logout():
    session.clear()
    return jsonify(user=None)


@app.get("/api/me")
def me():
    return jsonify(user=session.get("user"))


@app.post("/api/contribute")
def contribute():
    name = current_user()
    if request.form.get("consent") != "yes":
        raise ValueError("Please agree to the data-use consent before contributing.")
    lang = language("collection_enabled")
    script = request.form.get("script") or lang["scripts"][0]["code"]
    if script not in {s["code"] for s in lang["scripts"]}:
        raise ValueError(f"Choose a script used for {lang['name']}.")
    category = request.form.get("category") or None
    if category and category not in languages.CATEGORIES:
        raise ValueError("Unknown recording category.")
    dialect = request.form.get("dialect", "").strip()[:60]
    if lang["code"] == "und" and not dialect:
        raise ValueError("Name the language you are recording in.")
    auto_text = request.form.get("auto_text", "").strip()[:MAX_TEXT] or None
    consent = "storage+research" + ("+training" if request.form.get("consent_training") == "yes" else "")
    email = request.form.get("email", "").strip()[:254] or None
    if email and not EMAIL_RE.match(email):
        raise ValueError("That email address doesn't look right. Leave it empty if you prefer.")
    gender, age_group = request.form.get("gender", ""), request.form.get("age_group", "")
    if gender not in GENDERS:
        raise ValueError("Choose a gender option (or 'Prefer not to say').")
    if age_group not in AGE_GROUPS:
        raise ValueError("Choose your age group.")
    self_severity = request.form.get("self_severity") or None  # self-reported, kept apart from the model's guess
    if self_severity and self_severity not in SELF_SEVERITIES:
        raise ValueError("Unknown severity option.")
    prompt = request.form.get("prompt", "")[:200]
    text = request.form.get("text", "").strip()
    if not text:
        raise ValueError("Type what you said in the text box.")
    if len(text) > MAX_TEXT:
        raise ValueError(f"Keep the text under {MAX_TEXT} characters.")
    y = read_audio(request.files.get("audio"))
    # the English models are never run on other languages
    result = predict([y]) if lang["screening_enabled"] else {"severity": "not_supported"}

    clip_id = uuid.uuid4().hex
    CONTRIB_DIR.mkdir(parents=True, exist_ok=True)
    sf.write(CONTRIB_DIR / f"{clip_id}.wav", y, SR)  # normalized 16 kHz mono, never the raw upload

    con = db()
    new_coupon = None
    with con:
        con.execute("INSERT OR IGNORE INTO users(name) VALUES (?)", (name,))
        before = con.execute("SELECT points FROM users WHERE name=?", (name,)).fetchone()[0]
        after = before + POINTS_PER_CLIP
        con.execute("UPDATE users SET points=? WHERE name=?", (after, name))
        con.execute("INSERT INTO clips(id, user, prompt, severity, text, language, script, dialect, category, auto_text, consent,"
                    " email, gender, age_group, self_severity) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (clip_id, name, prompt, result["severity"], text, lang["code"], script, dialect or None, category,
                     auto_text, consent, email, gender, age_group, self_severity))
        if after // POINTS_PER_COUPON > before // POINTS_PER_COUPON:
            # shortcut: coupon is a locally generated code; hook up a real partner/voucher API to make it redeemable
            new_coupon = {"code": "VAANI-" + secrets.token_hex(4).upper(), "value": "Reward code (redemption depends on future partner integration)"}
            con.execute("INSERT INTO coupons(code, user, value) VALUES (?,?,?)",
                        (new_coupon["code"], name, new_coupon["value"]))
    # the clip's details beside its WAV, so the folder is a self-contained dataset (app.db stays the source of truth)
    row = dict(con.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone())
    (CONTRIB_DIR / f"{clip_id}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = user_summary(con, name)
    con.close()
    return jsonify(analysis=result, new_coupon=new_coupon, **summary)


@app.get("/api/contributions")
def contributions():
    name = current_user()
    con = db()
    try:
        rows = con.execute("SELECT id, created, language, script, dialect, category, prompt, text, auto_text, consent"
                           " FROM clips WHERE user=? ORDER BY created DESC", (name,)).fetchall()
    finally:
        con.close()
    return jsonify(contributions=[dict(r) for r in rows])


@app.get("/api/rewards")
def rewards():
    name = current_user()
    con = db()
    try:
        return jsonify(user_summary(con, name))
    finally:
        con.close()


if __name__ == "__main__":
    app.run(debug=False, port=int(os.environ.get("PORT", 5055)))
