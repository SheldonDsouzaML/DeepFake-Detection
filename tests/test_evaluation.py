import pytest

from backend.app.services.evaluation import evaluate_binary_scores


def test_evaluation_reports_threshold_and_ranking_metrics():
    report = evaluate_binary_scores([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])

    assert report.sample_count == 4
    assert report.accuracy == 1.0
    assert report.balanced_accuracy == 1.0
    assert report.precision == 1.0
    assert report.recall == 1.0
    assert report.false_positive_rate == 0.0
    assert report.roc_auc == 1.0
    assert report.average_precision == 1.0


def test_auc_handles_tied_scores():
    report = evaluate_binary_scores([0, 1], [0.5, 0.5])
    assert report.roc_auc == 0.5


@pytest.mark.parametrize(
    ("labels", "scores"),
    [([], []), ([0], [0.2]), ([0, 1], [0.2]), ([0, 2], [0.2, 0.8]),
     ([0, 1], [0.2, float("nan")]), ([0, 1], [-0.1, 0.8])],
)
def test_invalid_evaluation_inputs_are_rejected(labels, scores):
    with pytest.raises(ValueError):
        evaluate_binary_scores(labels, scores)


def test_invalid_threshold_is_rejected():
    with pytest.raises(ValueError):
        evaluate_binary_scores([0, 1], [0.1, 0.9], threshold=1.1)


def test_calibration_error_is_bounded():
    report = evaluate_binary_scores([0, 1, 1, 0], [0.1, 0.8, 0.7, 0.3])
    assert 0 <= report.expected_calibration_error <= 1
    assert 0 <= report.brier_score <= 1
