---
title: VAANI
emoji: 🗣️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
---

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
`model.joblib` (the trained detector, 30 MB compressed) is in the repo; the TORGO / UA-Speech data is not. The `train.py` step below rebuilds the model.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python train.py torgo-dataset ua-speech   # TORGO in ./torgo-dataset, UA-Speech parquet in ./ua-speech (both optional: no args = download TORGO, TORGO only)
.venv/bin/python eval_asr.py          # speech-to-text accuracy on dysarthric words (downloads Whisper models)
.venv/bin/python test_app.py         # self-check of the API
.venv/bin/python app.py              # open http://localhost:5055
```

## Deploy (Railway)
Railway builds the `Dockerfile` as is. Not free: the app keeps ~2-3 GB of RAM in use (Whisper `large-v3-turbo`), billed on the Hobby plan.
1. railway.com > New Project > Deploy from GitHub repo (or `railway init && railway up` from this folder).
2. Add a **Volume** to the service, mount path `/data`.
3. Service Variables:
   - `SPEECHBRIDGE_DB=/data/app.db` (accounts, recordings and the login-cookie key live on the volume and survive redeploys)
   - `RAILWAY_RUN_UID=0` (the image runs as uid 1000, but volumes mount as root; without this the app can't write to `/data`)
4. Settings > Networking > Generate Domain. Railway sets `PORT`; the container listens on it.

To cut RAM/cost, change `ARG ASR=large-v3-turbo` to `small` in the Dockerfile (faster, less accurate).

## Deploy (free, Hugging Face Spaces)
Free CPU Spaces give 16 GB RAM, which Whisper `large-v3-turbo` needs. Other free hosts cap at 0.5-1 GB.
1. Create a Space at huggingface.co/new-space with SDK **Docker** (blank template).
2. In the Space's Settings > Variables and secrets, add a secret `SPEECHBRIDGE_SECRET` (any long random string, e.g. `python -c "import secrets;print(secrets.token_hex(32))"`).
3. Upload (the 30 MB `model.joblib` goes too, the gitignored data does not):
   ```bash
   pip install -U huggingface_hub && hf auth login
   hf upload <your-name>/<space-name> . . --repo-type space --exclude ".venv/*" "torgo-dataset/*" "ua-speech/*" "data/*" "dys_demo/*" "normal demo/*" ".git/*" "__pycache__/*" "*.log"
   ```
4. Open `https://<your-name>-<space-name>.hf.space` directly (not the framed page on huggingface.co: login cookies and the microphone are blocked inside the frame).

Free Spaces have no persistent disk: accounts and contributed clips in `data/` are lost when the Space restarts or sleeps (after 48 h idle). Speech to text takes a few seconds per clip on the 2 free CPUs; change `ARG ASR=large-v3-turbo` to `small` in the Dockerfile for faster, less accurate results.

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
