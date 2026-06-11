from __future__ import annotations

from collections.abc import Iterable


def apk(actual: Iterable[str], predicted: Iterable[str], k: int = 7) -> float:
    actual_set = set(actual)
    if not actual_set:
        return 0.0

    score = 0.0
    hits = 0
    for rank, product in enumerate(list(predicted)[:k], start=1):
        if product in actual_set:
            hits += 1
            score += hits / rank

    return score / min(len(actual_set), k)


def mapk(actual: list[list[str]], predicted: list[list[str]], k: int = 7) -> float:
    if not actual:
        return 0.0
    return sum(apk(a, p, k) for a, p in zip(actual, predicted, strict=False)) / len(actual)


def recall_at_k(actual: Iterable[str], predicted: Iterable[str], k: int = 7) -> float:
    actual_set = set(actual)
    if not actual_set:
        return 0.0
    return len(actual_set.intersection(list(predicted)[:k])) / len(actual_set)


def precision_at_k(actual: Iterable[str], predicted: Iterable[str], k: int = 7) -> float:
    return len(set(actual).intersection(list(predicted)[:k])) / k
