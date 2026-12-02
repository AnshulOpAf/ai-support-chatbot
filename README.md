# AI Support Chatbot

A customer-support chatbot built end to end: validated training data, a fine-tuned
DistilBERT intent classifier (PyTorch + Hugging Face Transformers), and a FastAPI JSON service.

## How it works

1. **Data** (`data/intents.json`): each intent has example messages and a reply. `src/data.py`
   validates it (no duplicates across intents, enough examples, no empty replies) before training.
2. **Training** (`src/train.py`): fine-tunes `distilbert-base-uncased` to map a message to an intent,
   using a stratified train/validation split and printing validation accuracy each epoch.
3. **Serving** (`src/app.py`): `POST /chat` classifies the message and returns the matching reply.
   If the model's confidence is below a threshold, it returns a fallback reply instead of guessing.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements.txt
```

## Run

```powershell
python -m pytest                      # check the data validation
python -m src.train                   # fine-tune and save to ./model
uvicorn src.app:app --reload          # start the API
```

Open http://127.0.0.1:8000/docs to try it in the browser, or:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/chat -Method Post -ContentType "application/json" -Body '{"message": "where is my package?"}'
```

Example response:

```json
{"intent": "order_status", "confidence": 0.97, "reply": "You can track your order using ..."}
```

## Limitations

- Small hand-written dataset (96 examples): good for a demo, not production.
- It picks from a fixed set of intents; it does not generate free-form text.
- Validation accuracy on 20 examples is a rough signal only.

## Ideas to extend

- Swap in a larger public intent dataset (e.g. Banking77) and compare accuracy.
- Add a confusion matrix / per-intent metrics.
- Add RAG or an LLM for answers beyond the fixed replies.
- Dockerize and deploy to AWS.
