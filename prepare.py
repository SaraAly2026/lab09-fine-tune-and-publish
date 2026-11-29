from sklearn.model_selection import train_test_split

from tickets_data import make_tickets

SPLIT_SEED = 42
SAMPLE_SIZES = [50, 100, 300]
EXPERIMENT_SEEDS = [42, 123, 2026]


def split_data(seed=SPLIT_SEED):
    """Split the dataset into training, validation and test sets."""
    df = make_tickets()

    train, remaining = train_test_split(
        df,
        test_size=0.4,
        random_state=seed,
        stratify=df["label"],
    )

    validation, test = train_test_split(
        remaining,
        test_size=0.5,
        random_state=seed,
        stratify=remaining["label"],
    )

    return train, validation, test


def sample_training(train, n, seed):
    """Select a stratified sample from the training data."""
    if n == len(train):
        return train.copy()

    sample, _ = train_test_split(
        train,
        train_size=n,
        random_state=seed,
        stratify=train["label"],
    )

    return sample


if __name__ == "__main__":
    train, validation, test = split_data()

    print("Training rows:", len(train))
    print("Validation rows:", len(validation))
    print("Test rows:", len(test))

    print("\nTraining label counts:")
    print(train["label"].value_counts())

    for size in SAMPLE_SIZES:
        sample = sample_training(train, size, SPLIT_SEED)
        print(f"\nSample size: {len(sample)}")
        print(sample["label"].value_counts())
