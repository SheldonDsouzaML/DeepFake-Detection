from PIL import Image

from backend.app.services.detector import PretrainedImageDetector


def test_detector_is_disabled_without_model_id(monkeypatch):
    monkeypatch.setattr("backend.app.services.detector.settings.image_model_id", None)

    result = PretrainedImageDetector().predict_image(Image.new("RGB", (32, 32)))

    assert result.status == "model_not_configured"
    assert result.prediction == "not_available"
    assert result.score is None


def test_detector_maps_explicit_manipulated_label(monkeypatch):
    monkeypatch.setattr(
        "backend.app.services.detector.settings.image_model_id",
        "example/reviewed-detector",
    )
    monkeypatch.setattr(
        "backend.app.services.detector.settings.image_manipulated_label",
        "fake",
    )
    monkeypatch.setattr(
        "backend.app.services.detector.settings.image_real_label",
        "real",
    )
    predictor = lambda image, top_k=None: [  # noqa: E731
        {"label": "real", "score": 0.12},
        {"label": "fake", "score": 0.88},
    ]

    result = PretrainedImageDetector(predictor=predictor).predict_image(
        Image.new("RGB", (32, 32))
    )

    assert result.status == "completed"
    assert result.prediction == "manipulated"
    assert result.score == 0.88
    assert result.model_version == "example/reviewed-detector"


def test_detector_does_not_guess_unknown_labels(monkeypatch):
    monkeypatch.setattr(
        "backend.app.services.detector.settings.image_model_id",
        "example/unknown-label-detector",
    )
    predictor = lambda image, top_k=None: [  # noqa: E731
        {"label": "synthetic_content", "score": 0.91}
    ]

    result = PretrainedImageDetector(predictor=predictor).predict_image(
        Image.new("RGB", (32, 32))
    )

    assert result.status == "insufficient_evidence"
    assert result.prediction == "not_available"
    assert result.score == 0.91
