import os

import gradio as gr
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

MODEL_PATH = os.getenv("MODEL", "model")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(DEVICE)

model.eval()


def classify_message(message):
    """Classify a customer support message."""

    if not message or not message.strip():
        raise gr.Error("Please enter a support message.")

    inputs = tokenizer(
        message,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)

        probabilities = torch.softmax(outputs.logits, dim=1)[0].cpu().tolist()

    return {
        model.config.id2label[i]: float(probability)
        for i, probability in enumerate(probabilities)
    }


demo = gr.Interface(
    fn=classify_message,
    inputs=gr.Textbox(
        lines=4,
        label="Customer Support Message",
        placeholder="Describe your problem here...",
    ),
    outputs=gr.Label(
        num_top_classes=4,
        label="Predicted Category",
    ),
    title="Bike Rental Support Classifier",
    description=(
        "A fine-tuned DistilBERT model that classifies "
        "bike rental support messages into four categories: "
        "billing, bike_fault, station, and account."
    ),
    examples=[
        ["I was charged twice for my bike rental."],
        ["The brakes are not working properly."],
        ["There are no bikes at the rental station."],
        ["I cannot log into my account."],
    ],
)


if __name__ == "__main__":
    demo.launch()
