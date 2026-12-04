# SpeechBridge: Project Summary

SpeechBridge is a web application for **dysarthric speech recognition** (speech-to-text: what the person says), **dysarthria detection and severity estimation**. It is built on the TORGO dataset ([Kaggle: pranaykoppula/torgo-audio](https://www.kaggle.com/datasets/pranaykoppula/torgo-audio)), with UA-Speech ([Hugging Face: extraordinarylab/ua-speech](https://huggingface.co/datasets/extraordinarylab/ua-speech)) added for severity grading. The app also lets people **contribute their speech** in exchange for **reward coupons**, and has a **practice game** whose difficulty adapts to the user's severity level.

---

## 1. Goals

| # | Goal | How it's delivered |
|---|------|--------------------|
| 0 | Recognise what a dysarthric (or any) person says | Whisper `small` speech-to-text (`faster-whisper`, CPU), served at `/api/transcribe`, "Speech to text" tab |
| 1 | Detect whether speech is dysarthric | Detector model trained on TORGO (`train.py`), served at `/api/analyze` |
| 2 | Estimate severity (none / mild / moderate / severe) | A second model, the severity grader, trained on the dysarthric speakers of TORGO + UA-Speech |
| 3 | Web interface | Single-page app in `static/`, with three tabs |
| 4 | Users contribute speech data | "Contribute & earn" tab, `/api/contribute`, clips saved to `data/contributions/` |
| 5 | Rewards for contributors | Points per clip, coupon codes at milestones (SQLite) |
| 6 | Speech-therapy style game | "Practice game" tab: level chosen by severity, stars/streaks/level-ups |

---

## 2. Datasets

### 2.1 TORGO (detector + grader)

- Recordings from **8 speakers with dysarthria** (cerebral palsy or ALS) and **7 control speakers** (no speech disorder).
- Kaggle archive: about 1.3 GB, **17,635 WAV files**, grouped by gender and condition (`F_Con`, `F_Dys`, `M_Con`, `M_Dys`), with array-mic and head-mic recordings. Unzipped into `torgo-dataset/` in this project.
- The speaker ID is parsed from each file path (e.g. `F01`, `MC02`) with the regex `[FM]C?\d{2}`.

### Severity labels (per speaker, from the TORGO documentation)

| Severity | Speakers |
|----------|----------|
| none (control) | FC01–FC03, MC01–MC04 |
| mild | F03, F04, M03 |
| moderate | M05 |
| severe | F01, M01, M02, M04 |

Defined in `speech_features.py → SPEAKER_SEVERITY`.

### 2.2 UA-Speech (severity grader only)

- Hugging Face copy, 57,396 clips (5.4 GB, Parquet), stored in `ua-speech/`. That folder has its own README; check the download with `check_uaspeech.py`.
- **12 dysarthric speakers (cerebral palsy), single words only, no healthy speakers.** Because there are no healthy speakers it is **not** used for the detector: the detector would learn "UA's recording setup = dysarthric".
- Its `severity` column runs from high (most severe) to very low (mildest). It is mapped to our levels in `train.py → UA_SEVERITY`:

| UA severity | Speakers | Our level |
|---|---|---|
| high | M01, M04, F03 | severe |
| medium | F02, M07 | moderate |
| low (51–75% intelligible) | F04, M05, M11 | moderate |
| very low | M08, M09, M10, F05 | mild |

- UA speaker IDs are prefixed `ua_` in training, because F03, F04, M01, M04 and M05 also exist in TORGO but are **different people**.
- Its own train/test split is ignored and the splits are merged, because we run our own leave-one-speaker-out evaluation.

---

## 3. Machine-learning pipeline

```
WAV → resample 16 kHz mono → trim silence → feature vector (134 dims)
      → Detector RF (dysarthric?) ──no──→ none
                     └─yes─→ Severity RF → {mild, moderate, severe}
```

**Features** (`speech_features.py`):
- 20 MFCCs, plus their first- and second-order deltas (mean and standard deviation of each)
- Spectral centroid, bandwidth, flatness, zero-crossing rate, RMS energy (mean and standard deviation)
- Pitch (librosa `piptrack`, voiced frames): mean and standard deviation, which capture monotone or unstable voicing. `yin` is not used because it segfaults with numba 0.68 / numpy 2.5.
- Duration and onset rate, a proxy for speaking rate (dysarthric speech is often slower)

**Models** (both `RandomForestClassifier(n_estimators=400, class_weight="balanced")`, saved together in `model.joblib`):
- `detect`: dysarthric vs healthy, trained on the 15 TORGO speakers
- `severity`: mild / moderate / severe, trained on 20 dysarthric speakers (8 TORGO + 12 UA-Speech)

The app reports P(none) = 1 − P(dysarthric), and P(level) = P(dysarthric) × P(level | dysarthric).

This two-stage setup beat a single 4-class model on TORGO (50.6% vs 45.6% end-to-end). It also beat gradient boosting, logistic regression and SVM in a comparison run during development. Dropping MFCC means, to reduce microphone effects, did not help.

**Evaluation**: **leave-one-speaker-out**. Each speaker is tested by a model that never heard them. This is the honest way to evaluate, because a random split lets the model memorise voices and inflates the scores (often to above 95%).

At most 600 clips are used per speaker, to balance the speakers and keep feature extraction fast. The severity grader is also tested **across datasets** (trained on UA-Speech, tested on TORGO, and the reverse) to check whether it learns dysarthria or just a dataset's recording conditions.

**Output**: `model.joblib`, which the web app loads.

### Results

From `train.log` (`train.py torgo-dataset ua-speech`). Each speaker is always tested by a model that never heard them.

**Detection** (TORGO, 8,454 clips from 15 speakers)

| Metric | Score |
|---|---|
| Per clip | **69.7%** |
| Per speaker (majority vote over their clips) | **80.0%** (12 of 15 speakers) |
| Healthy clips correctly called healthy | 66.7% (2,682 / 4,018) |

**Severity grader** (11,635 dysarthric clips from 20 speakers)

| Metric | TORGO-only grader | TORGO + UA-Speech grader (shipped) |
|---|---|---|
| Accuracy on TORGO dysarthric speakers | 53.4% | 53.3% |
| Accuracy on UA-Speech speakers | 34.4% (≈ chance) | **49.8%** |
| Accuracy on all 20 dysarthric speakers | | 51.2% |

Per level, all 20 speakers (combined grader): mild P 0.65 / R 0.67 · moderate 0.45 / 0.44 · severe 0.41 / 0.40.

**Across datasets** (3 levels, so chance is about 33%)

| Trained on → tested on | Accuracy |
|---|---|
| UA-Speech → TORGO | 40.0% |
| TORGO → UA-Speech | 34.4% |

**End-to-end, 4 levels, on TORGO** (detector + grader): **49.0%** (50.6% with the TORGO-only grader)

Confusion matrix (rows = true label, columns = predicted; order none, mild, moderate, severe):
```
none      [2682 1235   17   84]
mild      [1132  337    1  330]
moderate  [  19   17    5  530]
severe    [  73  694  183 1115]
```

**Decision rule used by the app** (`app.py → SIGNS_ABOVE`, set to 80% at the owner's request). The app averages the detector's score over the **3 recordings** and shows only **Dysarthria: Yes** (score above 80%, plus the severity from the grader) or **Dysarthria: No**. The score itself is never shown or sent to the browser.

From `train.py`'s threshold table (scores averaged per held-out speaker):

| Rule | Healthy wrongly told "Yes" | Dysarthric told "Yes" |
|---|---|---|
| 1 recording, cut-off 50% (first version) | 33% | 74% |
| 3 recordings, cut-off 65% (previous version) | 6% | 59% |
| **3 recordings, cut-off 80% (now)** | **0%** | **28%** (severe 43%, moderate 51%, mild 0%) |

The cost: at 80%, no healthy person is told "Yes", but most people with dysarthria, and every mild case, are told "No". Lowering `SIGNS_ABOVE` catches more cases at the price of false alarms.

The browser also turns off its echo cancellation, noise suppression and automatic volume when recording, because they reshape the sound compared to the training recordings.

**How to read these numbers:**
- **Detection is the most reliable part.** It's 70% per clip and 80% per speaker. A third of healthy clips are flagged as dysarthric (usually graded "mild"), and two thirds of mild clips are judged healthy.
- **Adding UA-Speech made the grader work on new speakers.** Trained on TORGO alone, it scores at chance on UA-Speech speakers. Trained on both, it reaches 49.8% on UA-Speech speakers it never heard, and it holds its 53% on TORGO.
- **The weak cross-dataset scores (34–40%)** show that the hand-made features carry a lot of recording-specific information. Adding more data of the same kind won't fix that; better features will (see section 7).
- **TORGO's only moderate speaker (M05)** is graded "severe" 93% of the time. TORGO itself describes M05 as moderate-to-severe, so this label is borderline.
- **Correction:** an earlier version of this summary reported 66.4% end-to-end accuracy and "no healthy clip flagged". That came from a bug: healthy clips the detector flagged were still counted as "none". The bug is fixed in `train.py`, and every number above was produced after the fix.

---

## 3b. Speech-to-text (what the person says)

- **Model:** OpenAI Whisper, run through `faster-whisper` (CTranslate2, int8 on CPU, no PyTorch needed). It is downloaded from Hugging Face on first use (`small` is ~460 MB) and loaded on the first request.
- **Choice of size:** measured with `eval_asr.py` on 300 single words (25 from each of the 12 UA-Speech speakers) from `asr_eval.log`. "Correct" means the recognised word matches exactly, ignoring case and punctuation, with digits read as words.

| Whisper model | All speakers | Mildest ("very low") | "low" | "medium" | Most severe ("high") | Seconds per clip (16 CPU threads) |
|---|---|---|---|---|---|---|
| tiny | 18.0% | 39.0% | 13.3% | 8.0% | 1.3% | 0.8 |
| base | 24.7% | 50.0% | 22.7% | 8.0% | 4.0% | 1.1 |
| **small** (used) | **30.3%** | **62.0%** | 30.7% | 8.0% | 2.7% | 2.8 |
| large-v3-turbo | 33.7% | 68.0% | 34.7% | 10.0% | 2.7% | 6.9 |

- **How to read this:** these are isolated words with no context, including rare words like "apothecary". That's harder than everyday sentences, where Whisper can use context, so expect better results on sentences. There's no healthy baseline: this UA-Speech copy has no healthy speakers.
- **What it means:** off-the-shelf Whisper understands mild dysarthria reasonably well, but not moderate or severe dysarthria (3–8%). Doing better means **fine-tuning on dysarthric speech** (see section 7).
- `small` is the default because `large-v3-turbo` is only 3 points better but 2.5× slower, and neither helps severe speech.
- Switch the model with the environment variable `SPEECHBRIDGE_ASR` (e.g. `large-v3-turbo` for slightly better accuracy, or `base` for faster answers).

---

## 4. Web application

### Backend (`app.py`, Flask + SQLite)

| Endpoint | Method | Input | Output |
|----------|--------|-------|--------|
| `/` | GET | none | The web UI |
| `/api/transcribe` | POST | `audio` (WAV) | `text`: what was said |
| `/api/analyze` | POST | 1–3 `audio` files (WAV) of the same person; scores are averaged | `dysarthric` (true when the score is above 80%), `severity` (`mild` / `moderate` / `severe`, or `none`), `clips`. The score is not returned |
| `/api/contribute` | POST | `audio`, `user`, `consent=yes`, `prompt`, `text` (what was said, required, up to 500 characters) | The analysis, plus `points`, `clips`, `coupons`, `new_coupon`, `next_coupon_in` |
| `/api/register`, `/api/login` | POST | JSON `user`, `password` (8–128 characters) | `user`; sets the login cookie |
| `/api/logout`, `/api/me` | POST, GET | none | `user` (or null) |
| `/api/rewards` | GET | the login cookie | the logged-in user's `points`, `clips`, `coupons`, `next_coupon_in` |

**Input checks**: maximum 10 MB per upload; audio must decode and be 0.3–30 s long; usernames must match `^[A-Za-z0-9_]{3,32}$`; consent is required to contribute; prompt text is capped at 200 characters. The server saves a normalised 16 kHz copy of each clip, never the raw uploaded file. Errors come back as JSON `{error: ...}` with HTTP 400 or 413.

**Database** (`data/app.db`):
- `users(name, points)`
- `clips(id, user, prompt, severity, created, text)`: one row per contributed WAV in `data/contributions/<id>.wav`; `text` is what the contributor typed they said (the label for training). Older databases gain the column on start-up, with their rows kept
- `coupons(code, user, value, created)`

### Rewards rules
- **+10 points** per accepted clip
- **One coupon per 50 points** (every 5 clips), with a code like `SB-3F9A12CD`
- Points and coupons are updated in a single database transaction

### Frontend (`static/index.html`, `static/app.js`)
Plain HTML/CSS/JS with no build step, styled with the taste-skill design kit (`static/assets/`: `system.css`, `system.js`, `motion/`). Don't edit the kit files; page-specific CSS is in a `<style>` block in `index.html`.

- **Look:** near-black background, white text and lime accent ("Soot and lime" palette), Geist font (Google Fonts), pill buttons. Each tool screen is controls on the left and a large "stage" card on the right, on the kit's 12-column grid; it stacks on a phone, where the tabs form a 2×2 grid.
- **Accessibility:** every control is 44px or taller. Text you read is white on black (above 7:1 contrast); grey is used only for labels. Tabs work with the arrow keys and have a sliding indicator. There's a skip link, visible focus rings and live regions for results.
- **Motion:** the header text enters once on load, buttons respond to hover and press, and tab panels fade in. Nothing moves on scroll.
- **Checks:** the skill's copy check passes (0 FAIL, 0 WARN). In its browser check, contrast, button contrast, tap size, focus and control names all pass. The landing-page structure rules (full-screen hero, one section per screen, photos, footer close) don't apply to an app and were skipped at the owner's request.

0. **Speech to text** (default tab): press, speak, press again, and the recognised words appear in large text. Earlier results are listed below. Recognition runs on this server.
1. **Check my speech**: read 3 sentences, one recording each (or upload 1–3 WAV files). Shows only "Dysarthria: Yes" with "Severity: Mild/Moderate/Severe", or "Dysarthria: No", plus a button to start the practice game. It sets the game's level to the severity, or to Mild when the answer is No.
2. **Practice game**:
   - Levels: **severe** (short words: "yes", "home"), **moderate** (2–3 syllable words: "water", "window"), **mild** (long words, sentences, tongue-twisters).
   - Matching tolerance depends on level: 50% edit distance at severe, 34% at moderate, 20% at mild. Users with more severe speech get more forgiving feedback.
   - Stars per correct word (more at harder levels), a streak counter, and **5 in a row moves you up a level**. Progress is saved in the browser.
   - Recognises the spoken word with Whisper on this server (`/api/transcribe`), so it works in any browser. The browser's own speech service failed with "network" errors, because it needs Google's servers. The severe level uses short real words (yes, no, home…) rather than syllables, which Whisper doesn't write down.
3. **Contribute & earn**: enter a username, read the prompted phrase, check the "What you said" text box (it starts as the prompt; edit it if you said something else), tick consent, then record and submit. Recording doesn't start until the username, the text and consent are filled in. Shows points, clips, points to the next coupon and coupon codes.

**Recording**: the browser captures microphone audio with the Web Audio API (echo cancellation, noise suppression and auto-gain turned off) and encodes **16-bit PCM WAV** itself, so the server needs no ffmpeg.

---

## 5. Project structure

```
speech_bridge/
├── PROJECT_SUMMARY.md   ← this file
├── README.md            quick start
├── requirements.txt     flask, librosa, soundfile, scikit-learn, joblib, kagglehub
├── speech_features.py   feature extraction + speaker→severity labels
├── train.py             extract features, leave-one-speaker-out + cross-dataset evaluation, save model.joblib
├── check_uaspeech.py    verify the UA-Speech download (splits, columns, per-speaker counts)
├── eval_asr.py          speech-to-text accuracy of Whisper models on dysarthric words, by severity
├── asr_eval.log         last eval_asr.py output
├── app.py               Flask API + SQLite rewards
├── test_app.py          API self-check (analyze, validation, coupon after 5 clips)
├── static/
│   ├── index.html       UI + styles
│   └── app.js           recorder, WAV encoder, game, rewards
├── model.joblib         (generated by train.py: detector + severity models)
├── train.log            last training/evaluation output
├── torgo-dataset/       TORGO dataset (unzipped, git-ignored)
├── .claude/launch.json  preview config for the Claude desktop app
└── data/                ua-speech/ (UA-Speech parquet + README), app.db, contributions/*.wav (git-ignored)
```

---

## 6. Setup and run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Train. Downloads TORGO automatically, or point it at an already-unzipped copy:
.venv/bin/python train.py                     # auto-download via kagglehub
.venv/bin/python train.py torgo-dataset                    # TORGO only
.venv/bin/python train.py torgo-dataset ua-speech     # TORGO + UA-Speech (what the shipped model uses)

.venv/bin/python test_app.py                  # self-check
.venv/bin/python app.py                       # http://localhost:5000
```

**If the Kaggle download stalls**: Kaggle throttles downloads without a login. Either:
- Create an API token (kaggle.com → Settings → API → *Create New Token*) and save it as `~/.kaggle/kaggle.json`, then rerun `train.py`, **or**
- Download the zip in a browser, unzip it, and run `train.py <folder>`.

The microphone needs `localhost` or HTTPS, which browsers require for security.

---

## 7. Limitations and future work

| Limitation | Upgrade path |
|------------|--------------|
| Detection is ~70% per clip; mild dysarthria is often missed, and a third of healthy clips are flagged | Use pretrained speech embeddings (wav2vec2 / HuBERT / WavLM, needs PyTorch), and average several clips per user for the decision (per-speaker vote is already 80%) |
| Severity labels are per speaker, with only 8 dysarthric speakers and just 1 "moderate", so severity output is a rough indicator | UA-Speech has been added. Next: better features (pretrained embeddings, see above), and user contributions labelled by clinicians |
| Speech-to-text uses off-the-shelf Whisper: 62% of words right for the mildest speakers, 3–8% for moderate and severe | Fine-tune Whisper on UA-Speech (it has the spoken word for every clip), tested on held-out speakers. Then personalise per user from their own "Contribute" recordings (each one stores the prompt text). Needs PyTorch; a GPU makes it practical |
| The game's recognition is off-the-shelf Whisper: good for mild speech, weak for severe (its tolerance for near-misses is wider at the severe level) | Fine-tune Whisper (see above); the game picks it up through `/api/transcribe` |
| Login is username + password only: no password reset, email check or rate limit on login attempts | Add email verification, password reset and rate limiting before real coupons are issued |
| Coupons are locally generated codes | Connect a partner or voucher API so they're redeemable |
| Contributed clips are not reviewed | Add a moderation/labelling queue before using them for training |
| Not a medical device | The UI says it is a screening aid; clinical validation would be needed |
