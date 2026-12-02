"""Load, validate, and split the intent dataset.

Bad training data silently produces a bad model, so we check the data
*before* training and fail loudly with a clear message.
"""
import json
from pathlib import Path

from sklearn.model_selection import train_test_split

MIN_EXAMPLES_PER_INTENT = 8


class DataError(ValueError):
    """Raised when the intents file is malformed."""


def load_intents(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    intents = raw.get("intents")
    validate_intents(intents)
    return intents


def validate_intents(intents) -> None:
    if not isinstance(intents, list) or not intents:
        raise DataError("'intents' must be a non-empty list.")

    seen_names = set()
    seen_examples = {}  # example text -> intent name

    for intent in intents:
        name = intent.get("name")
        if not name or not isinstance(name, str):
            raise DataError(f"Every intent needs a string 'name': {intent}")
        if name in seen_names:
            raise DataError(f"Duplicate intent name: '{name}'")
        seen_names.add(name)

        if not str(intent.get("response", "")).strip():
            raise DataError(f"Intent '{name}' has no response.")

        examples = intent.get("examples", [])
        if len(examples) < MIN_EXAMPLES_PER_INTENT:
            raise DataError(
                f"Intent '{name}' has {len(examples)} examples; "
                f"need at least {MIN_EXAMPLES_PER_INTENT}."
            )

        for text in examples:
            if not isinstance(text, str) or not text.strip():
                raise DataError(f"Intent '{name}' has an empty example.")
            key = text.strip().lower()
            if key in seen_examples and seen_examples[key] != name:
                raise DataError(
                    f"'{text}' appears under both '{seen_examples[key]}' and '{name}'."
                )
            seen_examples[key] = name


def build_dataset(intents: list[dict]):
    """Turn intents into parallel lists of texts and integer labels."""
    names = sorted(i["name"] for i in intents)
    label2id = {n: idx for idx, n in enumerate(names)}
    id2label = {idx: n for n, idx in label2id.items()}

    texts, labels = [], []
    for intent in intents:
        for text in intent["examples"]:
            texts.append(text.strip())
            labels.append(label2id[intent["name"]])
    return texts, labels, label2id, id2label


def split_dataset(texts, labels, test_size=0.2, seed=42):
    """Stratified split: every intent appears in both train and validation."""
    return train_test_split(
        texts, labels, test_size=test_size, stratify=labels, random_state=seed
    )
