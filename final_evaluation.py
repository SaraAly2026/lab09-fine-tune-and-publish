from pathlib import Path

import pandas as pd

from evaluate import (
    evaluate_predictions,
    get_classification_report,
    get_confusion_matrix,
)
from finetune import predict, train_model
from prepare import sample_training, split_data
from tickets_data import LABELS

REPORT_DIR = Path("reports")
MODEL_DIR = Path("model")


def evaluate_dataset(model, tokenizer, data, name):
    predictions = predict(
        model,
        tokenizer,
        data["text"].tolist(),
    )

    metrics = evaluate_predictions(data["label"], predictions)

    report = get_classification_report(data["label"], predictions)

    matrix = get_confusion_matrix(data["label"], predictions)

    print(f"\n{name} Results")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(report)

    results = data.copy()
    results["prediction"] = predictions
    results["correct"] = results["label"] == results["prediction"]

    results.to_csv(
        REPORT_DIR / f"{name}_predictions.csv",
        index=False,
    )

    pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS,
    ).to_csv(REPORT_DIR / f"{name}_confusion_matrix.csv")

    (REPORT_DIR / f"{name}_report.txt").write_text(
        report,
        encoding="utf-8",
    )

    return {"dataset": name, **metrics}


def main():
    REPORT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    train, validation, test = split_data()
    sample = sample_training(train, 300, seed=42)

    model, tokenizer, history = train_model(
        sample,
        validation,
        variant="full",
        seed=42,
        learning_rate=5e-5,
        epochs=10,
    )

    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    pd.DataFrame(history).to_csv(
        REPORT_DIR / "final_training_history.csv",
        index=False,
    )

    own_messages = pd.read_csv("data/own_messages.csv")

    results = [
        evaluate_dataset(model, tokenizer, test, "test"),
        evaluate_dataset(model, tokenizer, own_messages, "own_messages"),
    ]

    pd.DataFrame(results).to_csv(
        REPORT_DIR / "final_metrics.csv",
        index=False,
    )

    print("\nFinal evaluation completed.")
    print("Model saved successfully.")


if __name__ == "__main__":
    main()
