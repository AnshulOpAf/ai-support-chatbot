from pathlib import Path

import pytest

from src.data import DataError, build_dataset, load_intents, validate_intents

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "intents.json"


def make_intent(name, examples, response="ok"):
    return {"name": name, "response": response, "examples": examples}


def many(prefix, n=10):
    return [f"{prefix} {i}" for i in range(n)]


def test_real_data_is_valid():
    intents = load_intents(DATA_PATH)
    texts, labels, label2id, id2label = build_dataset(intents)
    assert len(texts) == len(labels)
    assert set(labels) == set(label2id.values())


def test_too_few_examples_rejected():
    with pytest.raises(DataError):
        validate_intents([make_intent("a", ["only one"])])


def test_duplicate_example_across_intents_rejected():
    a = make_intent("a", many("a") + ["shared"])
    b = make_intent("b", many("b") + ["Shared"])
    with pytest.raises(DataError):
        validate_intents([a, b])


def test_missing_response_rejected():
    with pytest.raises(DataError):
        validate_intents([make_intent("a", many("a"), response=" ")])
