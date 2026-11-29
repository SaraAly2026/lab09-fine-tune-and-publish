import importlib

import gradio as gr
import pytest
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification

from finetune import predict
from tickets_data import LABELS

MODEL_ID = "SaraAly/lakeshore-ticket-sorter"


@pytest.fixture(scope="module")
def application():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("MODEL", MODEL_ID)
        return importlib.import_module("app")


def test_app_returns_all_labels(application):
    scores = application.classify_message("I was charged twice for my rental.")

    assert set(scores) == set(LABELS)
    assert len(scores) == 4


def test_app_probabilities_sum_to_one(application):
    scores = application.classify_message("The bike brakes are broken.")

    assert sum(scores.values()) == pytest.approx(1.0)
    assert all(0 <= score <= 1 for score in scores.values())


@pytest.mark.parametrize("message", ["", "   "])
def test_app_rejects_empty_input(application, message):
    with pytest.raises(gr.Error, match="Please enter"):
        application.classify_message(message)


def test_saved_model_reload(application, tmp_path):
    texts = ["I cannot log into my account."]

    before = predict(application.model, application.tokenizer, texts)

    application.model.save_pretrained(tmp_path)

    reloaded = AutoModelForSequenceClassification.from_pretrained(tmp_path)

    after = predict(reloaded, application.tokenizer, texts)

    assert before == after


def test_model_card_headings():
    path = hf_hub_download(
        repo_id=MODEL_ID,
        filename="README.md",
    )

    with open(path, encoding="utf-8") as file:
        content = file.read().lower()

    for heading in [
        "intended use",
        "training data",
        "results",
        "limitations",
    ]:
        assert f"## {heading}" in content
