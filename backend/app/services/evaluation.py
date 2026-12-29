"""Metrics for evaluating frozen binary image-detector scores.

Labels use 0 for authentic/real and 1 for manipulated/synthetic. Scores must be
finite values in [0, 1] and represent the model score for class 1.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class EvaluationReport:
    sample_count: int
    positive_count: int
    negative_count: int
    threshold: float
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    false_positive_rate: float
    roc_auc: float
    average_precision: float
    brier_score: float
    expected_calibration_error: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def _validate(labels: Iterable[int], scores: Iterable[float]) -> tuple[list[int], list[float]]:
    y = list(labels)
    p = [float(value) for value in scores]
    if len(y) != len(p) or not y:
        raise ValueError("Labels and scores must have the same non-zero length.")
    if any(value not in (0, 1) or isinstance(value, bool) for value in y):
        raise ValueError("Labels must be integers: 0 (authentic) or 1 (manipulated).")
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in p):
        raise ValueError("Scores must be finite values between 0 and 1.")
    if len(set(y)) != 2:
        raise ValueError("Evaluation requires at least one sample from each class.")
    return y, p


def _roc_auc(labels: list[int], scores: list[float]) -> float:
    positives = [score for label, score in zip(labels, scores) if label == 1]
    negatives = [score for label, score in zip(labels, scores) if label == 0]
    wins = sum(1.0 if pos > neg else 0.5 if pos == neg else 0.0
               for pos in positives for neg in negatives)
    return wins / (len(positives) * len(negatives))


def _average_precision(labels: list[int], scores: list[float]) -> float:
    ranked = sorted(zip(scores, labels), reverse=True)
    positives = sum(labels)
    seen = hits = area = 0
    index = 0
    while index < len(ranked):
        score = ranked[index][0]
        group = []
        while index < len(ranked) and ranked[index][0] == score:
            group.append(ranked[index][1])
            index += 1
        seen += len(group)
        hits += sum(group)
        if hits:
            area += (hits / seen) * (sum(group) / positives)
    return area


def evaluate_binary_scores(
    labels: Iterable[int],
    scores: Iterable[float],
    *,
    threshold: float = 0.5,
    calibration_bins: int = 10,
) -> EvaluationReport:
    """Calculate threshold, ranking and calibration metrics for a held-out set."""
    y, p = _validate(labels, scores)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    if calibration_bins < 1:
        raise ValueError("Calibration bins must be at least 1.")

    tp = fp = tn = fn = 0
    for label, score in zip(y, p):
        predicted = int(score >= threshold)
        if label == 1 and predicted == 1:
            tp += 1
        elif label == 0 and predicted == 1:
            fp += 1
        elif label == 0 and predicted == 0:
            tn += 1
        else:
            fn += 1

    positives, negatives = sum(y), len(y) - sum(y)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / positives
    specificity = tn / negatives
    accuracy = (tp + tn) / len(y)
    brier = sum((score - label) ** 2 for label, score in zip(y, p)) / len(y)

    ece = 0.0
    for bin_index in range(calibration_bins):
        lower = bin_index / calibration_bins
        upper = (bin_index + 1) / calibration_bins
        members = [
            (label, score) for label, score in zip(y, p)
            if lower <= score < upper or (bin_index == calibration_bins - 1 and score == 1)
        ]
        if members:
            confidence = sum(score for _, score in members) / len(members)
            observed = sum(label for label, _ in members) / len(members)
            ece += len(members) / len(y) * abs(confidence - observed)

    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return EvaluationReport(
        sample_count=len(y),
        positive_count=positives,
        negative_count=negatives,
        threshold=threshold,
        true_positive=tp,
        false_positive=fp,
        true_negative=tn,
        false_negative=fn,
        accuracy=accuracy,
        balanced_accuracy=(recall + specificity) / 2,
        precision=precision,
        recall=recall,
        f1=f1,
        false_positive_rate=fp / negatives,
        roc_auc=_roc_auc(y, p),
        average_precision=_average_precision(y, p),
        brier_score=brier,
        expected_calibration_error=ece,
    )
