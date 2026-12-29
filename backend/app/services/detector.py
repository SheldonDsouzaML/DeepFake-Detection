from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from PIL import Image

from backend.app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class DetectorResult:
    status: str
    prediction: str = "not_available"
    score: float | None = None
    model_version: str | None = None
    message: str = "No image detector is configured."


class PretrainedImageDetector:
    """Lazily loads a configured Hugging Face image-classification checkpoint.

    The model is loaded once per application process. Exact class labels must be
    configured explicitly; unknown labels are never guessed or silently remapped.
    """

    def __init__(self, predictor: Any | None = None) -> None:
        self._predictor = predictor
        self._loaded = predictor is not None

    def _load(self) -> None:
        if self._loaded:
            return
        if not settings.image_model_id:
            raise RuntimeError("IMAGE_MODEL_ID is not configured.")

        # Heavy ML dependencies are imported only when inference is requested.
        from transformers import pipeline

        kwargs: dict[str, Any] = {
            "task": "image-classification",
            "model": settings.image_model_id,
            "device": settings.image_device,
        }
        if settings.image_model_revision:
            kwargs["revision"] = settings.image_model_revision
        self._predictor = pipeline(**kwargs)
        self._loaded = True

    def predict_image(self, image: Image.Image) -> DetectorResult:
        if not settings.image_model_id and self._predictor is None:
            return DetectorResult(
                status="model_not_configured",
                message="Configure IMAGE_MODEL_ID and class labels on the inference server.",
            )

        try:
            self._load()
            outputs = self._predictor(image, top_k=None)
            if outputs and isinstance(outputs[0], list):
                outputs = outputs[0]
            if not outputs:
                return DetectorResult(
                    status="insufficient_evidence",
                    message="The image model returned no class scores.",
                )

            best = max(outputs, key=lambda item: float(item["score"]))
            label = str(best["label"]).strip().casefold()
            score = max(0.0, min(1.0, float(best["score"])))
            real_label = settings.image_real_label.strip().casefold()
            manipulated_label = settings.image_manipulated_label.strip().casefold()

            if label == real_label:
                prediction = "real"
            elif label == manipulated_label:
                prediction = "manipulated"
            else:
                return DetectorResult(
                    status="insufficient_evidence",
                    score=score,
                    model_version=settings.image_model_id,
                    message=(
                        f"Model class {best['label']!r} is not mapped. "
                        "Review the checkpoint labels before enabling predictions."
                    ),
                )

            if score < settings.image_min_score:
                prediction = "uncertain"

            version = settings.image_model_id
            if settings.image_model_revision:
                version = f"{version}@{settings.image_model_revision}"

            return DetectorResult(
                status="completed",
                prediction=prediction,
                score=score,
                model_version=version,
                message=(
                    "Image analysed by a configured pretrained model. "
                    "The returned score is an uncalibrated model score."
                ),
            )
        except Exception as exc:
            logger.exception("Pretrained image inference failed")
            return DetectorResult(
                status="model_unavailable",
                model_version=settings.image_model_id,
                message=f"Image inference is temporarily unavailable ({type(exc).__name__}).",
            )


class ImageDetectorRouter:
    """Select an explicitly configured image detector without conflating tasks."""

    def __init__(self) -> None:
        self._transformers = PretrainedImageDetector()
        self._onnx = None

    def predict_image(self, image: Image.Image) -> DetectorResult:
        backend = settings.image_detector_backend.strip().casefold()
        if backend == "transformers":
            return self._transformers.predict_image(image)
        if backend == "detectra_onnx":
            if self._onnx is None:
                from backend.app.services.onnx_detector import DetectraOnnxDetector

                self._onnx = DetectraOnnxDetector()
            return self._onnx.predict_image(image)
        return DetectorResult(
            status="model_not_configured",
            message=(
                f"Unsupported IMAGE_DETECTOR_BACKEND={backend!r}. "
                "Choose 'transformers' or 'detectra_onnx'."
            ),
        )


# One lazy router per API process; model weights are not loaded at import time.
detector = ImageDetectorRouter()
