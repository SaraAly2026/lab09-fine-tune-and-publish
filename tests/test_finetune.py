import pandas as pd
import pytest
import torch
from transformers import AutoTokenizer

from finetune import (
    LABEL2ID,
    MAX_LENGTH,
    MODEL_NAME,
    build_model,
    predict,
    tokenize_data,
    train_model,
)


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)


@pytest.fixture
def tiny_data():
    return pd.DataFrame(
        {
            "text": [
                "I was charged twice.",
                "The bike has broken brakes.",
                "The station is not working.",
                "I cannot access my account.",
            ],
            "label": [
                "billing",
                "bike_fault",
                "station",
                "account",
            ],
        }
    )


def test_tokenization_truncates_and_preserves_labels(tokenizer):
    frame = pd.DataFrame(
        {
            "text": ["bike " * 500],
            "label": ["bike_fault"],
        }
    )

    records = tokenize_data(frame, tokenizer)

    assert len(records[0]["input_ids"]) == MAX_LENGTH
    assert records[0]["labels"] == LABEL2ID["bike_fault"]


def test_head_only_freezes_body():
    model = build_model("head_only", seed=42)

    assert all(not p.requires_grad for p in model.distilbert.parameters())

    assert all(p.requires_grad for p in model.classifier.parameters())


def test_full_model_is_trainable():
    model = build_model("full", seed=42)

    assert all(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize("variant", ["head_only", "full"])
def test_body_weight_changes(variant, tiny_data):
    initial = build_model(variant, seed=42)

    before = {
        name: param.detach().cpu().clone()
        for name, param in initial.distilbert.named_parameters()
    }

    del initial

    model, _, history = train_model(
        tiny_data,
        tiny_data,
        variant=variant,
        seed=42,
        learning_rate=5e-5,
        epochs=1,
    )

    changed = any(
        not torch.equal(before[name], param.detach().cpu())
        for name, param in model.distilbert.named_parameters()
    )

    assert changed == (variant == "full")
    assert len(history) == 1


def test_training_reproducibility(tiny_data):
    settings = {
        "variant": "head_only",
        "seed": 42,
        "learning_rate": 1e-3,
        "epochs": 1,
    }

    first, _, first_history = train_model(tiny_data, tiny_data, **settings)

    second, _, second_history = train_model(tiny_data, tiny_data, **settings)

    assert first_history[0]["training_loss"] == pytest.approx(
        second_history[0]["training_loss"], abs=1e-5
    )

    assert torch.allclose(
        first.classifier.weight,
        second.classifier.weight,
        atol=1e-5,
    )


def test_model_memorizes_tiny_batch(tiny_data):
    model, tokenizer, _ = train_model(
        tiny_data,
        tiny_data,
        variant="full",
        seed=42,
        learning_rate=5e-5,
        epochs=20,
    )

    predictions = predict(model, tokenizer, tiny_data["text"].tolist())

    assert predictions == tiny_data["label"].tolist()
