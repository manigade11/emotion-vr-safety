# models.py
# OLD
# from transformers import pipeline

# NEW
import transformers
import whisper
pipeline = transformers.pipeline



# 1) Emotion classifier (text-based)
emotion_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    return_all_scores=True
)

# 2) Toxicity classifier
toxicity_classifier = pipeline(
    "text-classification",
    model="unitary/toxic-bert"
)

# Categories for safety logic
EMOTION_SAFE = {"joy", "love", "optimism", "calm", "trust", "neutral"}
EMOTION_UNSAFE = {"anger", "fear", "sadness", "disgust", "pessimism", "anxiety"}


def analyze_text(text: str):
    """
    Text ni tesukoni:
    - Emotion scores
    - Toxicity
    - Safety score (0–100)
    - Risk level (low/medium/high)
    return chestundi.
    """

    # 1) Emotion predictions
    emotion_results = emotion_classifier(text)[0]  # list of dicts
    emotions = {item["label"].lower(): float(item["score"]) for item in emotion_results}

    safe_emotion_score = sum(
        score for label, score in emotions.items()
        if any(safe in label for safe in EMOTION_SAFE)
    )
    unsafe_emotion_score = sum(
        score for label, score in emotions.items()
        if any(unsafe in label for unsafe in EMOTION_UNSAFE)
    )

    # 2) Toxicity prediction
    tox_result = toxicity_classifier(text)[0]  # {'label': 'toxic'/'non-toxic', 'score': ...}
    tox_label = tox_result["label"].lower()
    tox_score = float(tox_result["score"]) if "toxic" in tox_label else 0.0

    # 3) Safety score calculation
    penalty_emotion = unsafe_emotion_score * 40.0
    penalty_toxicity = tox_score * 60.0

    raw_score = 100.0 - (penalty_emotion + penalty_toxicity)
    safety_score = max(0.0, min(100.0, raw_score))

    # 4) Risk level mapping
    if safety_score >= 75:
        risk_level = "low"
    elif safety_score >= 50:
        risk_level = "medium"
    else:
        risk_level = "high"

    return {
        "input_text": text,
        "emotions": emotion_results,
        "toxicity": tox_result,
        "unsafe_emotion_score": unsafe_emotion_score,
        "toxicity_score": tox_score,
        "safety_score": round(safety_score, 2),
        "risk_level": risk_level,
    }



# Load Whisper model once (small = ok on CPU, change to 'base' if slow/fast balance kavali)
stt_model = whisper.load_model("small")


def transcribe_audio(file_path: str) -> str:
    """
    Audio file path ichte, Whisper use chesi English transcript return chestundi.
    """
    result = stt_model.transcribe(file_path, language="en")
    text = result.get("text", "").strip()
    return text

