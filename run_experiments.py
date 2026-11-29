from pathlib import Path

import pandas as pd
import torch

from baselines import train_majority, train_tfidf
from evaluate import evaluate_predictions
from finetune import DEVICE, predict, train_model
from prepare import (
    EXPERIMENT_SEEDS,
    SAMPLE_SIZES,
    sample_training,
    split_data,
)

REPORT_DIR = Path("reports")

SETTINGS = {
    "head_only": 1e-3,
    "full": 5e-5,
}


def run_experiments():
    REPORT_DIR.mkdir(exist_ok=True)

    train, validation, _ = split_data()

    results = []
    epoch_logs = []

    print("Device:", DEVICE)

    for size in SAMPLE_SIZES:
        for seed in EXPERIMENT_SEEDS:
            print(f"\nSample size: {size} | Seed: {seed}")

            sample = sample_training(train, size, seed)

            # Majority baseline
            majority = train_majority(sample)
            predictions = majority.predict(validation[["text"]])

            results.append(
                {
                    "model": "majority",
                    "sample_size": size,
                    "seed": seed,
                    **evaluate_predictions(validation["label"], predictions),
                }
            )

            # TF-IDF baseline
            tfidf = train_tfidf(sample, seed)
            predictions = tfidf.predict(validation["text"])

            results.append(
                {
                    "model": "tfidf",
                    "sample_size": size,
                    "seed": seed,
                    **evaluate_predictions(validation["label"], predictions),
                }
            )

            # DistilBERT variants
            for variant, learning_rate in SETTINGS.items():
                model, tokenizer, history = train_model(
                    sample,
                    validation,
                    variant=variant,
                    seed=seed,
                    learning_rate=learning_rate,
                    epochs=10,
                )

                predictions = predict(
                    model,
                    tokenizer,
                    validation["text"].tolist(),
                )

                results.append(
                    {
                        "model": variant,
                        "sample_size": size,
                        "seed": seed,
                        **evaluate_predictions(validation["label"], predictions),
                    }
                )

                for record in history:
                    epoch_logs.append(
                        {
                            "model": variant,
                            "sample_size": size,
                            "seed": seed,
                            **record,
                        }
                    )

                del model, tokenizer

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # Save progress after each neural model
                pd.DataFrame(results).to_csv(
                    REPORT_DIR / "experiment_results.csv",
                    index=False,
                )

                pd.DataFrame(epoch_logs).to_csv(
                    REPORT_DIR / "epoch_logs.csv",
                    index=False,
                )

    print("\nAll experiments completed.")
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    run_experiments()
