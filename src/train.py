"""Fine-tune DistilBERT to classify user messages into intents.

Run from the project root:  python -m src.train
"""
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import build_dataset, load_intents, split_dataset

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "intents.json"
MODEL_DIR = ROOT / "model"

BASE_MODEL = "distilbert-base-uncased"
EPOCHS = 10
BATCH_SIZE = 16
LEARNING_RATE = 5e-5
MAX_LEN = 64
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode(tokenizer, texts, labels) -> TensorDataset:
    """Text -> token ids (+ attention mask), packaged with labels."""
    enc = tokenizer(
        texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt"
    )
    return TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels))


@torch.no_grad()
def accuracy(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for ids, mask, y in loader:
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        correct += (logits.argmax(dim=-1).cpu() == y).sum().item()
        total += len(y)
    return correct / total


def main() -> None:
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    intents = load_intents(DATA_PATH)  # validates the data first
    texts, labels, label2id, id2label = build_dataset(intents)
    x_train, x_val, y_train, y_val = split_dataset(texts, labels, seed=SEED)
    print(f"{len(x_train)} train / {len(x_val)} validation examples, {len(label2id)} intents")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(label2id), id2label=id2label, label2id=label2id
    ).to(device)

    train_loader = DataLoader(encode(tokenizer, x_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(encode(tokenizer, x_val, y_val), batch_size=BATCH_SIZE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for ids, mask, y in train_loader:
            optimizer.zero_grad()
            out = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=y.to(device))
            out.loss.backward()
            optimizer.step()
            total_loss += out.loss.item()
        val_acc = accuracy(model, val_loader, device)
        print(f"epoch {epoch:2d}  train loss {total_loss / len(train_loader):.4f}  val accuracy {val_acc:.2%}")

    MODEL_DIR.mkdir(exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    print(f"Saved model to {MODEL_DIR}")


if __name__ == "__main__":
    main()
