import numpy as np
from PIL import Image

from backend.app.services.onnx_detector import (
    IMAGE_SIZE,
    MODEL_ID,
    MODEL_REVISION,
    DetectraOnnxDetector,
    preprocess_image,
)


class FakeTensor:
    def __init__(self, name):
        self.name = name


class FakeSession:
    def get_inputs(self):
        return [FakeTensor("pixel_values")]

    def get_outputs(self):
        return [FakeTensor("logit")]

    def run(self, output_names, feed):
        assert output_names == ["logit"]
        assert feed["pixel_values"].shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
        return [np.asarray([[2.0]], dtype=np.float32)]


def test_preprocessing_returns_normalized_nchw_float32():
    tensor = preprocess_image(Image.new("RGB", (640, 480), "white"))
    assert tensor.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert tensor.dtype == np.float32
    assert np.isfinite(tensor).all()


def test_onnx_adapter_maps_high_ai_score_to_manipulated():
    detector = DetectraOnnxDetector(session=FakeSession())
    result = detector.predict_image(Image.new("RGB", (500, 500), "black"))
    assert result.status == "completed"
    assert result.prediction == "ai_generated"
    assert result.score > 0.5
    assert result.model_version == f"{MODEL_ID}@{MODEL_REVISION}"


def test_onnx_adapter_maps_low_ai_score_to_real():
    class LowScoreSession(FakeSession):
        def run(self, output_names, feed):
            return [np.asarray([[-2.0]], dtype=np.float32)]

    result = DetectraOnnxDetector(session=LowScoreSession()).predict_image(
        Image.new("RGB", (500, 500), "black")
    )
    assert result.status == "completed"
    assert result.prediction == "real"
