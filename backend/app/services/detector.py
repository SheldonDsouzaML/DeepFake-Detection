from dataclasses import dataclass


@dataclass
class DetectorResult:
    status: str
    prediction: str = "not_available"
    score: float | None = None
    model_version: str | None = None
    message: str = "No trained detector is configured."


class DetectorNotConfigured:
    """Safe placeholder: never fabricate predictions before a model is trained."""

    def predict_image(self, image):
        return DetectorResult(status="model_not_configured")

    def predict_frames(self, frames):
        return [DetectorResult(status="model_not_configured") for _ in frames]


detector = DetectorNotConfigured()
