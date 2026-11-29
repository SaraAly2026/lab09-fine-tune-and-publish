from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

REPORT_DIR = Path("reports")


def main():
    matrix = pd.read_csv(
        REPORT_DIR / "test_confusion_matrix.csv",
        index_col=0,
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix.to_numpy(),
        display_labels=matrix.index.tolist(),
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=True,
    )

    ax.set_title("Test Set Confusion Matrix")

    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Confusion matrix saved successfully.")


if __name__ == "__main__":
    main()
