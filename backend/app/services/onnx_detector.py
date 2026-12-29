"""ONNX Runtime adapter for the Detectra v3 synthetic-image classifier.

This adapter is intentionally separate from face-manipulation/video detection.
The model file is downloaded at deployment time and is never committed.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from backend.app.config import settings

logger = logging.getLogger(__name__)

MODEL_ID = "TensorFold/detectra-v1"
MODEL_REVISION = "d8709d3c39aa69ab862748badce0d4a06e90bf4c"
MODEL_SHA256 = "1414b9aafaa01a644ed706224973f09b53a1388282104409862df9893b1b962b"
IMAGE_SIZE = 384
RESIZE_SHORT_EDGE = 440
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Match the model card's resize, center-crop and ImageNet normalization."""
    image = image.convert("RGB")
    width, height = image.size
    scale = RESIZE_SHORT_EDGE / min(width, height)
    resized = image.resize(
        (round(width * scale), round(height * scale)),
        resample=Image.Resampling.BILINEAR,
    )
    left = (resized.width - IMAGE_SIZE) // 2
    top = (resized.height - IMAGE_SIZE) // 2
    cropped = resized.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))
    pixels = np.asarray(cropped, dtype=np.float32) / 255.0
    pixels = (pixels - MEAN) / STD
    return np.transpose(pixels, (2, 0, 1))[None, ...].astype(np.float32)


class DetectraOnnxDetector:
    """Lazy CPU ONNX inference; injectable session keeps tests model-free."""

    def __init__(self, session: Any | None = None) -> None:
        self._session = session

    def _load(self) -> None:
        if self._session is not None:
            return
        model_path = Path(settings.image_model_path).expanduser() if settings.image_model_path else None
        if model_path is None or not model_path.is_file():
            raise FileNotFoundError("IMAGE_MODEL_PATH does not point to a model file.")
        import onnxruntime as ort

        self._session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError("Unexpected ONNX graph signature; expected one input and one output.")
        if inputs[0].name != "pixel_values":
            raise RuntimeError(f"Unexpected ONNX input name: {inputs[0].name}")
        if outputs[0].name != "logit":
            raise RuntimeError(f"Unexpected ONNX output name: {outputs[0].name}")

    def predict_image(self, image: Image.Image):
        from backend.app.services.detector import DetectorResult

        try:
            self._load()
            input_name = self._session.get_inputs()[0].name
            output_name = self._session.get_outputs()[0].name
            raw = np.asarray(
                self._session.run([output_name], {input_name: preprocess_image(image)} )[0],
                dtype=np.float32,
            ).reshape(-1)
            if raw.size != 1 or not np.isfinite(raw[0]):
                raise RuntimeError("The ONNX model returned an invalid scalar logit.")
            logit = float(raw[0])
            score = float(1.0 / (1.0 + np.exp(-np.clip(logit, -80.0, 80.0))))
            threshold = settings.detectra_threshold
            prediction = "ai_generated" if score >= threshold else "real"
            return DetectorResult(
                status="completed",
                prediction=prediction,
                score=score,
                model_version=f"{MODEL_ID}@{MODEL_REVISION}",
                message=(
                    "Detectra v3 estimated an AI-generated image score. "
                    "The score is model output, not a calibrated probability."
                ),
            )
        except Exception as exc:
            logger.exception("Detectra ONNX inference failed")
            return DetectorResult(
                status="model_unavailable",
                model_version=f"{MODEL_ID}@{MODEL_REVISION}",
                message=f"Image inference is temporarily unavailable ({type(exc).__name__}).",
            )
