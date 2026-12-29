from typing import Literal

from pydantic import BaseModel, Field


class EvidenceFrame(BaseModel):
    timestamp_seconds: float = Field(ge=0)
    frame_index: int = Field(ge=0)
    status: Literal["not_analysed", "analysed", "error"] = "not_analysed"


class AnalysisResponse(BaseModel):
    status: Literal[
        "model_not_configured",
        "model_unavailable",
        "completed",
        "insufficient_evidence",
    ]
    media_type: Literal["image", "video"]
    message: str
    prediction: Literal["real", "manipulated", "ai_generated", "uncertain", "not_available"] = "not_available"
    # This is the model's raw class score, not a calibrated probability of authenticity.
    score: float | None = Field(default=None, ge=0, le=1)
    model_version: str | None = None
    evidence: list[EvidenceFrame] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
