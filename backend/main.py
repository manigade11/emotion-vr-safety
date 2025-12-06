# main.py
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from models import analyze_text, transcribe_audio
import tempfile
import os
from pathlib import Path


app = FastAPI(
    title="Emotion Safety Layer API",
    description="VR/Chat ki Emotion + Toxicity Safety Score ichche backend",
    version="1.0.0"
)

# CORS (frontend / Unity nundi call cheyadaniki)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # later restrict cheyyachu
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    text: str


@app.get("/")
def root():
    return {"message": "Emotion Safety Layer API running"}


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    """
    Frontend/Unity e endpoint ki POST request chesi text pampistadi.
    Return: safety score + risk level + detailed info.
    """
    result = analyze_text(req.text)
    return result

@app.post("/analyze-audio")
async def analyze_audio(file: UploadFile = File(...)):
    """
    Audio file (e.g., WAV/MP3) upload chesthe:
    1) Whisper tho speech-to-text
    2) Text meeda analyze_text()
    3) Transcript + analysis return chestundi
    """
    # 1) temp file lo save cheyyadam
    suffix = Path(file.filename).suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        audio_bytes = await file.read()
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        # 2) Speech-to-text
        transcript = transcribe_audio(tmp_path)

        # 3) Sentiment/Toxicity analysis
        analysis = analyze_text(transcript)

        return {
            "transcript": transcript,
            "analysis": analysis
        }
    finally:
        # 4) Clean up temp file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


"""cd ~/emotion-vr-safety/backend
source .venv/bin/activate
python -m uvicorn main:app --reload
"""