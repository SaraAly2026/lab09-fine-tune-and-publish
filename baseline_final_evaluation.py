from pathlib import Path

import pandas as pd

from baselines import train_majority, train_tfidf
from evaluate import evaluate_predictions
from prepare import sample_training, split_data


def main():
    train, _, test = split_data()
    sample = sample_training(train, 300, seed=42)

    majority = train_majority(sample)
    tfidf = train_tfidf(sample, seed=42)

    predictions = {
        "majority": majority.predict(test[["text"]]),
        "tfidf": tfidf.predict(test["text"]),
    }

    results = []

    for name, predicted in predictions.items():
        metrics = evaluate_predictions(test["label"], predicted)

        results.append({"model": name, **metrics})

        print(f"\n{name}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Macro F1: {metrics['macro_f1']:.4f}")

    Path("reports").mkdir(exist_ok=True)

    pd.DataFrame(results).to_csv(
        "reports/baseline_test_metrics.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
