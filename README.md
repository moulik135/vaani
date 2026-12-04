# VAANI | वाणी (formerly SpeechBridge)

EVERY VOICE DESERVES TO BE HEARD.


Dysarthric speech recognition (speech-to-text), dysarthria detection and severity estimation (TORGO + UA-Speech), with a web app that has:

0. **Speech to text**: say anything and see the words. Uses Whisper `large-v3-turbo` on this server, with no audio sent elsewhere. Good on mild dysarthria, weak on severe; see PROJECT_SUMMARY.md section 3b.
1. **Check my speech**: read 3 sentences aloud. Shows only "Dysarthria: Yes" (averaged score above 80%) with a severity of mild, moderate or severe, or "Dysarthria: No". It sets the game's level.
2. **Practice game**: say the word shown on screen. The difficulty follows your severity: short words for severe, longer words for moderate, sentences and tongue-twisters for mild. Words are recognised by Whisper on this server. Stars and streaks reward you, and 5 correct in a row moves you up a level.
3. **Contribute & earn**: record the prompted phrase and type what you said in the text box (consent required). Each clip earns 10 points and every 50 points earns a coupon code. Clips are stored at 16 kHz in `data/contributions/` for future training.

## VAANI front end
- Single page app in `static/` (`index.html`, `app.js`, `vaani.css`), hash-routed public site (`#/`, `#/about`, `#/how-it-works`, `#/research`, `#/contribute`, `#/privacy`, `#/contact`, `#/login`, `#/register`) and workspace (`#/app/dashboard`, `recognize`, `insights`, `practice`, `voice-lab`). Brand SVGs in `static/brand/`.
- Language capabilities and Voice Lab prompts come from `languages.py` via `GET /api/languages` and `GET /api/prompts`. Only English runs Whisper and the dysarthria models (experimental); other languages are collection + manual transcript, and `/api/transcribe` / `/api/analyze` answer `422 {"status": "not_supported"}` for them.
- `POST /api/contribute` also takes `language`, `script`, `dialect`, `category`, `auto_text`, `consent_training` (defaults: English/Latin, so old clients still work). `GET /api/contributions` lists the logged-in user's clips. Old clips keep NULL language (shown as "Not recorded", never guessed).
- Not built yet (needs backend work): roles/Research Console, medical-history questionnaire, consent withdrawal, data export/deletion, password reset/email, audio review statuses.

## Run
`model.joblib` (the trained detector) is not in the repo because it is over GitHub's 100 MB limit, and the TORGO / UA-Speech data is not included either. The `train.py` step below rebuilds the model.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python train.py torgo-dataset ua-speech   # TORGO in ./torgo-dataset, UA-Speech parquet in ./ua-speech (both optional: no args = download TORGO, TORGO only)
.venv/bin/python eval_asr.py          # speech-to-text accuracy on dysarthric words (downloads Whisper models)
.venv/bin/python test_app.py         # self-check of the API
.venv/bin/python app.py              # open http://localhost:5055
```

## How it works
- Each speaker in TORGO gets a severity label (`speech_features.py`): F01/M01/M02/M04 are severe, M05 is moderate, F03/F04/M03 are mild, and the control speakers are none.
- Features: MFCC + Δ + ΔΔ statistics, spectral stats, pitch (piptrack), duration and onset rate.
- Two RandomForests: a detector (dysarthric vs healthy) and a severity grader (trained on dysarthric speakers only).
- Severity grader trained on TORGO + UA-Speech (UA has no healthy speakers, so it isn't used for the detector).
- Evaluation is **leave-one-speaker-out**: detection is 69.7% per clip and 80% per speaker. The grader scores 51.2% over 20 unseen speakers (3 levels). End-to-end 4-class accuracy on TORGO is 49.0%. See PROJECT_SUMMARY.md for details.

## Known limits
- Severity labels are per speaker, and only 8 speakers have dysarthria (just 1 is "moderate"). Treat the severity output as a rough indicator, not a diagnosis.
- "Check my speech" says Yes only above an 80% score: no healthy test speaker was flagged, but only 28% of dysarthric speakers were (no mild ones).
- Contributing needs an account (username + password, stored as a salted hash; the login is a signed session cookie). Coupons are locally generated codes and are not yet redeemable anywhere.
