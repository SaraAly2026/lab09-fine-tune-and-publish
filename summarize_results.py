from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPORT_DIR = Path("reports")


def summarize_results():
    results = pd.read_csv(
        REPORT_DIR / "experiment_results.csv"
    )

    summary = (
        results.groupby(["model", "sample_size"])
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_min=("accuracy", "min"),
            accuracy_max=("accuracy", "max"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_min=("macro_f1", "min"),
            macro_f1_max=("macro_f1", "max"),
        )
        .reset_index()
    )

    summary["accuracy_range"] = (
        summary["accuracy_max"] - summary["accuracy_min"]
    )

    summary["macro_f1_range"] = (
        summary["macro_f1_max"] - summary["macro_f1_min"]
    )

    summary.to_csv(
        REPORT_DIR / "summary_results.csv",
        index=False,
    )

    print(summary.round(4).to_string(index=False))

    for metric, title in [
        ("accuracy", "Validation Accuracy"),
        ("macro_f1", "Validation Macro F1"),
    ]:
        plt.figure(figsize=(9, 6))

        for model, group in summary.groupby("model"):
            group = group.sort_values("sample_size")

            plt.plot(
                group["sample_size"],
                group[f"{metric}_mean"],
                marker="o",
                label=model,
            )

            plt.fill_between(
                group["sample_size"],
                group[f"{metric}_min"],
                group[f"{metric}_max"],
                alpha=0.15,
            )

        plt.xlabel("Training Sample Size")
        plt.ylabel(title)
        plt.title(f"Learning Curve - {title}")
        plt.xticks([50, 100, 300])
        plt.ylim(0, 1)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            REPORT_DIR / f"learning_curve_{metric}.png",
            dpi=300,
        )

        plt.close()

    print("\nSummary and learning curves saved.")


if __name__ == "__main__":
    summarize_results()