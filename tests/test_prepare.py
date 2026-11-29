import pytest

from prepare import sample_training, split_data
from tickets_data import LABELS


@pytest.mark.parametrize("seed", [42, 123, 2026])
def test_split_sizes_and_no_overlap(seed):
    train, validation, test = split_data(seed)

    assert len(train) == 720
    assert len(validation) == 240
    assert len(test) == 240

    train_ids = set(train["ticket_id"])
    validation_ids = set(validation["ticket_id"])
    test_ids = set(test["ticket_id"])

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)


@pytest.mark.parametrize("size", [50, 100, 300])
def test_training_sample(size):
    train, _, _ = split_data()
    sample = sample_training(train, size, seed=42)

    assert len(sample) == size
    assert set(sample["label"]) == set(LABELS)
    assert set(sample["ticket_id"]).issubset(set(train["ticket_id"]))


def test_split_reproducibility():
    first_split = split_data(seed=42)
    second_split = split_data(seed=42)

    for first, second in zip(first_split, second_split, strict=True):
        assert first["ticket_id"].tolist() == second["ticket_id"].tolist()


def test_sample_reproducibility():
    train, _, _ = split_data()

    first = sample_training(train, 100, seed=42)
    second = sample_training(train, 100, seed=42)

    assert first["ticket_id"].tolist() == second["ticket_id"].tolist()
