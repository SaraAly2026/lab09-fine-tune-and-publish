from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

from prepare import SAMPLE_SIZES, sample_training, split_data


def train_majority(train):
    """Train the most common label baseline."""
    model = DummyClassifier(strategy="most_frequent")
    model.fit(train[["text"]], train["label"])
    return model


def train_tfidf(train, seed=42):
    """Train the TF-IDF and logistic regression baseline."""
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )

    model.fit(train["text"], train["label"])
    return model


if __name__ == "__main__":
    train, validation, _ = split_data()

    for size in SAMPLE_SIZES:
        sample = sample_training(train, size, seed=42)

        majority = train_majority(sample)
        tfidf = train_tfidf(sample)

        majority_predictions = majority.predict(validation[["text"]])
        tfidf_predictions = tfidf.predict(validation["text"])

        majority_accuracy = accuracy_score(
            validation["label"], majority_predictions
        )
        tfidf_accuracy = accuracy_score(
            validation["label"], tfidf_predictions
        )

        print(f"\nTraining size: {size}")
        print(f"Majority accuracy: {majority_accuracy:.4f}")
        print(f"TF-IDF accuracy: {tfidf_accuracy:.4f}")