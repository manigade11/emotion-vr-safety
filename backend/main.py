# main.py
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from models import analyze_text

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

"""cd ~/emotion-vr-safety/backend
source .venv/bin/activate
python -m uvicorn main:app --reload
"""