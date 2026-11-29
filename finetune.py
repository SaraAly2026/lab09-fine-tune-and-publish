import random

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)

from tickets_data import LABELS

MODEL_NAME = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}


def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def tokenize_data(frame, tokenizer):
    """Tokenize messages and preserve their labels."""
    records = []

    for row in frame.itertuples():
        encoded = tokenizer(
            row.text,
            truncation=True,
            max_length=MAX_LENGTH,
        )
        encoded["labels"] = LABEL2ID[row.label]
        records.append(encoded)

    return records


def build_model(variant, seed):
    """Load DistilBERT and configure trainable parameters."""
    if variant not in {"head_only", "full"}:
        raise ValueError(f"Unknown variant: {variant}")

    set_seed(seed)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        label2id=LABEL2ID,
        id2label=ID2LABEL,
    )

    if variant == "head_only":
        for parameter in model.distilbert.parameters():
            parameter.requires_grad = False

    return model.to(DEVICE)


def predict(model, tokenizer, texts):
    """Predict the category of each message."""
    model.eval()
    predictions = []
    device = next(model.parameters()).device

    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            batch = list(texts[start : start + BATCH_SIZE])

            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(device)

            outputs = model(**inputs)
            ids = outputs.logits.argmax(dim=1).cpu().tolist()
            predictions.extend(ID2LABEL[i] for i in ids)

    return predictions


def train_model(
    train,
    validation,
    variant,
    seed=42,
    learning_rate=2e-5,
    epochs=3,
):
    """Train and evaluate one DistilBERT variant."""
    set_seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = build_model(variant, seed)

    dataset = tokenize_data(train, tokenizer)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    generator = torch.Generator().manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collator,
        generator=generator,
    )

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=learning_rate,
    )

    history = []

    for epoch in range(epochs):
        model.train()

        if variant == "head_only":
            model.distilbert.eval()

        total_loss = 0.0
        total_examples = 0

        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}

            optimizer.zero_grad()

            outputs = model(**batch)
            loss = outputs.loss

            loss.backward()
            optimizer.step()

            count = batch["labels"].size(0)
            total_loss += loss.item() * count
            total_examples += count

        predictions = predict(
            model,
            tokenizer,
            validation["text"].tolist(),
        )

        accuracy = accuracy_score(
            validation["label"],
            predictions,
        )

        average_loss = total_loss / total_examples

        history.append(
            {
                "epoch": epoch + 1,
                "training_loss": average_loss,
                "validation_accuracy": accuracy,
            }
        )

        print(
            f"{variant} | Epoch {epoch + 1}/{epochs} | "
            f"Loss: {average_loss:.4f} | "
            f"Val Accuracy: {accuracy:.4f}"
        )

    return model, tokenizer, history


if __name__ == "__main__":
    from prepare import sample_training, split_data

    train, validation, _ = split_data()
    sample = sample_training(train, 50, seed=42)

    print("Device:", DEVICE)

    settings = {
        "head_only": 1e-3,
        "full": 5e-5,
    }

    for variant, learning_rate in settings.items():
        print(f"\nTraining: {variant}")
        print(f"Learning rate: {learning_rate}")

        model, tokenizer, history = train_model(
            sample,
            validation,
            variant=variant,
            seed=42,
            learning_rate=learning_rate,
            epochs=10,
        )

        del model, tokenizer

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
