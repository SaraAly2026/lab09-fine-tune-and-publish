from sklearn.metrics import accuracy_score

from baselines import train_majority, train_tfidf
from prepare import sample_training, split_data


def test_tfidf_beats_majority():
    train, validation, _ = split_data()
    sample = sample_training(train, 100, seed=42)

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

    assert tfidf_accuracy > majority_accuracy