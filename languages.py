"""Language capability registry and Voice Lab prompts. The frontend reads both from the API, never hardcodes them.

Only English has automatic processing, and it is experimental (see README / PROJECT_SUMMARY.md).
Other languages: collection and manual transcripts only, until a validated model is configured.
"""

SCRIPTS = {"Latn": "Latin", "Deva": "Devanagari", "Guru": "Gurmukhi", "Arab": "Perso-Arabic", "Beng": "Bengali",
           "Gujr": "Gujarati", "Taml": "Tamil", "Telu": "Telugu", "Knda": "Kannada", "Mlym": "Malayalam"}

_EN_NOTES = ("Experimental. Whisper large-v3-turbo got about 34% of isolated UA-Speech words exactly right, less on severe speech. "
             "The dysarthria detector catches only about 28% of dysarthric speakers at its threshold and no mild cases; "
             "severity is right about half the time. Not clinically validated.")


def _lang(code, name, scripts, **caps):
    return {"code": code, "name": name, "scripts": [{"code": s, "name": SCRIPTS[s]} for s in scripts],
            "collection_enabled": True, "manual_transcription_enabled": True,
            "automatic_transcription_enabled": caps.get("asr", False), "screening_enabled": caps.get("screen", False),
            "severity_enabled": caps.get("screen", False), "model_name": caps.get("model"),
            "validation_status": caps.get("status", "not_evaluated"), "last_evaluation": caps.get("evaluated"),
            "notes": caps.get("notes", "Voice collection with manual transcripts only. Automatic transcription and "
                                       "screening stay off until a model is validated for this language.")}


LANGUAGES = [
    _lang("en-IN", "English", ["Latn"], asr=True, screen=True, status="experimental", evaluated="2026-11-26",
          model="Whisper large-v3-turbo (faster-whisper, CPU) + Random Forest detector/severity (TORGO, UA-Speech)", notes=_EN_NOTES),
    _lang("hi-IN", "Hindi", ["Deva", "Latn"]),
    _lang("hi-Latn", "Hinglish", ["Latn", "Deva"]),
    _lang("pa-IN", "Punjabi", ["Guru", "Arab"]),
    _lang("bn-IN", "Bengali", ["Beng"]),
    _lang("mr-IN", "Marathi", ["Deva"]),
    _lang("gu-IN", "Gujarati", ["Gujr"]),
    _lang("ta-IN", "Tamil", ["Taml"]),
    _lang("te-IN", "Telugu", ["Telu"]),
    _lang("kn-IN", "Kannada", ["Knda"]),
    _lang("ml-IN", "Malayalam", ["Mlym"]),
    _lang("ur-IN", "Urdu", ["Arab", "Deva"]),
    _lang("und", "Other", ["Latn", "Deva", "Arab"]),
]
BY_CODE = {l["code"]: l for l in LANGUAGES}

CATEGORIES = {"common_words": "Common words", "everyday_phrases": "Everyday phrases", "questions": "Questions",
              "long_sentences": "Long sentences", "phonetic": "Phonetically diverse sentences",
              "conversation": "Natural conversation", "language_specific": "Language-specific prompts"}

# For a language/script with no written prompts: an instruction, and the contributor types what they said.
OPEN = {"common_words": "Say a few common words in {lang}, one at a time.",
        "everyday_phrases": "Say a short everyday phrase in {lang}.",
        "questions": "Ask a simple question in {lang}.",
        "long_sentences": "Say one long sentence in {lang}, for example about your day.",
        "phonetic": "Say a sentence in {lang} with many different sounds, such as a tongue-twister.",
        "conversation": "Talk naturally in {lang} for up to 30 seconds about anything you like.",
        "language_specific": "Say a greeting, proverb or phrase that is special to {lang}."}

PROMPTS = {
    ("en-IN", "Latn"): {
        "common_words": ["water", "yes", "no", "help", "doctor", "family", "morning", "phone", "thank you", "medicine"],
        "everyday_phrases": ["Please call me tomorrow", "I would like a glass of water", "Open the door",
                             "The weather is nice today", "Turn on the light", "Thank you very much", "Help me please"],
        "questions": ["Where is the bathroom?", "What time is it?", "Can you help me, please?", "How are you today?",
                      "When is my appointment?"],
        "long_sentences": ["I would like to book an appointment for next Tuesday afternoon.",
                           "Please remind me to take my medicine after dinner tonight.",
                           "The train to the city leaves from platform two at half past nine."],
        # Harvard sentences (IEEE 1969, public domain)
        "phonetic": ["The birch canoe slid on the smooth planks.", "Glue the sheet to the dark blue background.",
                     "It's easy to tell the depth of a well.", "These days a chicken leg is a rare dish.",
                     "The quick brown fox jumps over the lazy dog."],
        "conversation": ["Describe what you did this morning.", "Tell us about a place you like to visit.",
                         "Talk about your favourite food and how it is made."],
        "language_specific": ["Please call Stella. Ask her to bring these things with her from the store.",
                              "She sells seashells by the seashore.", "Red lorry, yellow lorry."],
    },
    ("hi-IN", "Deva"): {
        "common_words": ["पानी", "हाँ", "नहीं", "मदद", "डॉक्टर", "परिवार", "सुबह", "धन्यवाद", "दवाई", "घर"],
        "everyday_phrases": ["मुझे पानी चाहिए", "दरवाज़ा खोलिए", "आज मौसम अच्छा है", "बत्ती जला दीजिए",
                             "बहुत बहुत धन्यवाद", "कृपया मेरी मदद कीजिए"],
        "questions": ["बाथरूम कहाँ है?", "अभी कितने बजे हैं?", "आप कैसे हैं?", "क्या आप मेरी मदद कर सकते हैं?"],
        "long_sentences": ["मुझे अगले मंगलवार दोपहर को डॉक्टर से मिलना है।",
                           "कृपया मुझे रात के खाने के बाद दवाई लेना याद दिलाइए।"],
        "conversation": ["आज सुबह आपने क्या किया, बताइए।", "अपने पसंदीदा खाने के बारे में बताइए।"],
        "language_specific": ["कच्चा पापड़, पक्का पापड़", "चंदू के चाचा ने चंदू की चाची को चाँदी के चम्मच से चटनी चटाई।"],
    },
    ("hi-Latn", "Latn"): {
        "everyday_phrases": ["Mujhe paani chahiye", "Kal milte hain", "Please door khol do", "Aaj weather accha hai"],
        "questions": ["Aap kaise ho?", "Bathroom kahan hai?", "Kitne baje hain?"],
        "conversation": ["Apne din ke baare mein batao."],
    },
}


def prompts(code, script, category):
    """Fixed prompts to read aloud, or one open instruction (open=True) where none are written yet."""
    lang = BY_CODE[code]
    fixed = PROMPTS.get((code, script), {}).get(category)
    if fixed:
        return {"prompts": fixed, "open": False}
    return {"prompts": [OPEN[category].format(lang="your language" if code == "und" else lang["name"])], "open": True}


assert all(c in BY_CODE and s in {x["code"] for x in BY_CODE[c]["scripts"]} and set(p) <= set(CATEGORIES)
           for (c, s), p in PROMPTS.items())
