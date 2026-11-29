from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from tickets_data import LABELS


def evaluate_predictions(y_true, y_pred):
    """Calculate model evaluation metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
    }


def get_classification_report(y_true, y_pred):
    return classification_report(
        y_true,
        y_pred,
        labels=list(LABELS),
        zero_division=0,
    )


def get_confusion_matrix(y_true, y_pred):
    return confusion_matrix(
        y_true,
        y_pred,
        labels=list(LABELS),
    )
