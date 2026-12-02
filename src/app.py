"""FastAPI service that serves the fine-tuned intent classifier.

Run from the project root:  uvicorn src.app:app --reload
"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import load_intents

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "intents.json"
MODEL_DIR = ROOT / "model"

CONFIDENCE_THRESHOLD = 0.60
FALLBACK_REPLY = (
    "Sorry, I didn't quite understand that. Could you rephrase, "
    "or ask for a human agent?"
)

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_DIR.exists():
        raise RuntimeError("No trained model found. Run `python -m src.train` first.")
    intents = load_intents(DATA_PATH)
    state["responses"] = {i["name"]: i["response"] for i in intents}
    state["tokenizer"] = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    state["model"] = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR)).eval()
    yield
    state.clear()


app = FastAPI(title="Support Chatbot", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)


class ChatResponse(BaseModel):
    intent: Optional[str]
    confidence: float
    reply: str


def predict(message: str) -> tuple[str, float]:
    """Return (best intent, probability) for a message."""
    inputs = state["tokenizer"](message, return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        logits = state["model"](**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    confidence, idx = probs.max(dim=-1)
    return state["model"].config.id2label[idx.item()], confidence.item()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    message = req.message.strip()
    if not message:
        return ChatResponse(intent=None, confidence=0.0, reply=FALLBACK_REPLY)

    intent, confidence = predict(message)
    if confidence < CONFIDENCE_THRESHOLD:
        return ChatResponse(intent=None, confidence=round(confidence, 4), reply=FALLBACK_REPLY)
    return ChatResponse(
        intent=intent,
        confidence=round(confidence, 4),
        reply=state["responses"][intent],
    )
