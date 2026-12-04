"""Self-check: python test_app.py (needs model.joblib from train.py)."""
import io, os, tempfile
import numpy as np, soundfile as sf

os.environ["SPEECHBRIDGE_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ["SPEECHBRIDGE_ASR"] = "tiny"  # fastest Whisper; accuracy is measured by eval_asr.py
from app import app  # noqa: E402

def wav(seconds=1.5):
    t = np.linspace(0, seconds, int(16000 * seconds), endpoint=False)
    y = 0.3 * np.sin(2 * np.pi * 180 * t) * (1 + np.sin(2 * np.pi * 3 * t))  # voiced-ish modulated tone
    b = io.BytesIO(); sf.write(b, y, 16000, format="WAV"); b.seek(0); return b

c = app.test_client()
r = c.post("/api/analyze", data={"audio": (wav(), "a.wav")})
assert r.status_code == 200 and r.json["clips"] == 1, r.json
assert set(r.json) == {"dysarthric", "severity", "clips"}, r.json  # the score is never sent
assert r.json["severity"] in (("mild", "moderate", "severe") if r.json["dysarthric"] else ("none",)), r.json

r = c.post("/api/analyze", data={"audio": [(wav(), "a.wav"), (wav(2), "b.wav"), (wav(1), "c.wav")]})
assert r.status_code == 200 and r.json["clips"] == 3, r.json
assert c.post("/api/analyze", data={"audio": [(wav(), f"{i}.wav") for i in range(4)]}).status_code == 400  # max 3
assert c.post("/api/analyze", data={}).status_code == 400

assert c.post("/api/analyze", data={"audio": (wav(0.1), "a.wav")}).status_code == 400  # too short
assert c.post("/api/analyze", data={"audio": (io.BytesIO(b"junk"), "a.wav")}).status_code == 400
# login: contributions and rewards need an account
ok = {"consent": "yes", "prompt": "hi", "text": "hello", "gender": "female", "age_group": "25-34"}
assert c.post("/api/contribute", data={**ok, "audio": (wav(), "a.wav")}).status_code == 401
assert c.get("/api/rewards").status_code == 401
assert c.get("/api/me").json == {"user": None}
assert c.post("/api/register", json={"user": "x/../y", "password": "longenough"}).status_code == 400
assert c.post("/api/register", json={"user": "tester_1", "password": "short"}).status_code == 400
assert c.post("/api/register", json={"user": "tester_1", "password": "correct horse"}).json == {"user": "tester_1"}
assert c.post("/api/register", json={"user": "tester_1", "password": "another one"}).status_code == 400  # taken
assert c.post("/api/logout").status_code == 200 and c.get("/api/me").json == {"user": None}
assert c.post("/api/login", json={"user": "tester_1", "password": "wrong pass"}).status_code == 401
assert c.post("/api/login", json={"user": "nobody_x", "password": "wrong pass"}).status_code == 401
assert c.post("/api/login", json={"user": "tester_1", "password": "correct horse"}).json == {"user": "tester_1"}
assert c.get("/api/me").json == {"user": "tester_1"}
import sqlite3
from app import DB_PATH
assert sqlite3.connect(DB_PATH).execute("SELECT password_hash FROM users").fetchone()[0].count("correct horse") == 0  # hashed

assert c.post("/api/contribute", data={"gender": "female", "age_group": "25-34", "consent": "no", "text": "hi", "audio": (wav(), "a.wav")}).status_code == 400
assert c.post("/api/contribute", data={"gender": "female", "age_group": "25-34", "consent": "yes", "text": "  ", "audio": (wav(), "a.wav")}).status_code == 400  # text required
assert c.post("/api/contribute", data={"gender": "female", "age_group": "25-34", "consent": "yes", "text": "x" * 501, "audio": (wav(), "a.wav")}).status_code == 400

coupons = []
for i in range(5):
    r = c.post("/api/contribute", data={"user": "someone_else", "consent": "yes", "prompt": "hi", "text": f"hello {i}", "gender": "prefer_not", "age_group": "65+", "audio": (wav(), "a.wav")})
    assert r.status_code == 200, r.json
    coupons.append(r.json["new_coupon"])
assert coupons[:4] == [None] * 4 and coupons[4]["code"].startswith("VAANI-"), coupons
s = c.get("/api/rewards").json
assert s["user"] == "tester_1" and s["points"] == 50 and s["clips"] == 5 and len(s["coupons"]) == 1 and s["next_coupon_in"] == 50, s
r = c.post("/api/transcribe", data={"audio": (wav(), "a.wav")})
assert r.status_code == 200 and isinstance(r.json["text"], str), r.json
assert c.post("/api/transcribe", data={}).status_code == 400
assert sqlite3.connect(DB_PATH).execute("SELECT DISTINCT user FROM clips").fetchall() == [("tester_1",)]  # a form "user" is ignored
# a second browser cannot see or spend tester_1's rewards
c2 = app.test_client()
assert c2.get("/api/rewards").status_code == 401
assert [r[0] for r in sqlite3.connect(DB_PATH).execute("SELECT text FROM clips ORDER BY created, text")] == [f"hello {i}" for i in range(5)]
# a database from before the text box gains the column and keeps its rows
old = os.path.join(tempfile.mkdtemp(), "old.db")
con = sqlite3.connect(old); con.execute("CREATE TABLE clips (id TEXT PRIMARY KEY, user TEXT, prompt TEXT, severity TEXT, created TEXT)")
con.execute("INSERT INTO clips VALUES ('a','u','p','none','t')"); con.commit(); con.close()
import app as appmod
appmod.DB_PATH = __import__("pathlib").Path(old)
assert appmod.db().execute("SELECT id, text FROM clips").fetchall()[0][:] == ("a", None)
assert "password_hash" in {r[1] for r in appmod.db().execute("PRAGMA table_info(users)")}
# language registry: only English runs models; other languages are collection + manual transcript
c = app.test_client()
langs = {l["code"]: l for l in c.get("/api/languages").json["languages"]}
assert langs["en-IN"]["automatic_transcription_enabled"] and not langs["hi-IN"]["automatic_transcription_enabled"]
assert not langs["hi-IN"]["screening_enabled"] and langs["hi-IN"]["collection_enabled"]
r = c.post("/api/transcribe", data={"language": "hi-IN", "audio": (wav(), "a.wav")})
assert r.status_code == 422 and r.json["status"] == "not_supported", r.json
assert c.post("/api/analyze", data={"language": "pa-IN", "audio": (wav(), "a.wav")}).json["status"] == "not_supported"
assert c.post("/api/analyze", data={"language": "xx", "audio": (wav(), "a.wav")}).status_code == 400
assert c.get("/api/prompts?language=hi-IN&script=Deva&category=questions").json["open"] is False
assert c.get("/api/prompts?language=ta-IN&script=Taml&category=questions").json["open"] is True
assert c.get("/api/prompts?language=ta-IN&script=Deva&category=questions").status_code == 400
assert c.get("/api/contributions").status_code == 401
c.post("/api/register", json={"user": "hindi_1", "password": "correct horse"})
hi = {"consent": "yes", "language": "hi-IN", "script": "Deva", "category": "questions", "prompt": "आप कैसे हैं?", "text": "आप कैसे हैं",
      "gender": "male", "age_group": "35-44", "email": "a@b.co", "self_severity": "mild"}
assert c.post("/api/contribute", data={**hi, "gender": "", "audio": (wav(), "a.wav")}).status_code == 400  # required
assert c.post("/api/contribute", data={**hi, "age_group": "12", "audio": (wav(), "a.wav")}).status_code == 400
assert c.post("/api/contribute", data={**hi, "email": "not-an-email", "audio": (wav(), "a.wav")}).status_code == 400
assert c.post("/api/contribute", data={**hi, "self_severity": "extreme", "audio": (wav(), "a.wav")}).status_code == 400
assert c.post("/api/contribute", data={**hi, "script": "Taml", "audio": (wav(), "a.wav")}).status_code == 400
assert c.post("/api/contribute", data={**hi, "category": "nope", "audio": (wav(), "a.wav")}).status_code == 400
assert c.post("/api/contribute", data={**hi, "language": "und", "audio": (wav(), "a.wav")}).status_code == 400  # name it
r = c.post("/api/contribute", data={**hi, "consent_training": "yes", "audio": (wav(), "a.wav")})
assert r.status_code == 200 and r.json["analysis"] == {"severity": "not_supported"} and r.json["points"] == 10, r.json
mine = c.get("/api/contributions").json["contributions"]
assert len(mine) == 1 and mine[0]["language"] == "hi-IN" and mine[0]["text"] == "आप कैसे हैं" and mine[0]["consent"] == "storage+research+training", mine
meta = __import__("json").loads((appmod.CONTRIB_DIR / f"{mine[0]['id']}.json").read_text(encoding="utf-8"))
assert meta["text"] == "आप कैसे हैं" and meta["gender"] == "male" and meta["age_group"] == "35-44" and meta["language"] == "hi-IN", meta
assert appmod.db().execute("SELECT email, gender, age_group, self_severity FROM clips WHERE user='hindi_1'").fetchone()[:] == ("a@b.co", "male", "35-44", "mild")
assert appmod.db().execute("SELECT language FROM clips WHERE id='a'").fetchone()[0] is None  # old rows: unknown, not guessed
print("all checks passed")
