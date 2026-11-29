from pathlib import Path

import pandas as pd

REPORT_DIR = Path("reports")


def analyze_errors(name):
    data = pd.read_csv(REPORT_DIR / f"{name}_predictions.csv")

    errors = data[data["label"] != data["prediction"]].copy()

    print(f"\n{name.upper()} ERROR ANALYSIS")
    print("Total messages:", len(data))
    print("Incorrect predictions:", len(errors))

    print("\nMisclassified messages:")

    print(errors[["text", "label", "prediction"]].to_string(index=False))

    print("\nMost common classification errors:")

    print(errors.groupby(["label", "prediction"]).size().sort_values(ascending=False))

    errors.to_csv(
        REPORT_DIR / f"{name}_errors.csv",
        index=False,
    )


if __name__ == "__main__":
    analyze_errors("test")
    analyze_errors("own_messages")
