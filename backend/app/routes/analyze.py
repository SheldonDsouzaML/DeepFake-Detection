from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.app.config import settings
from backend.app.schemas import AnalysisResponse, EvidenceFrame
from backend.app.services.detector import detector
from backend.app.services.media import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    MediaValidationError,
    sample_video_frames,
    validate_image,
    write_upload_to_temp,
)

router = APIRouter(prefix="/api/v1/analyze", tags=["analysis"])


async def _read_limited(file: UploadFile) -> bytes:
    limit = settings.max_upload_mb * 1024 * 1024
    content = await file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.max_upload_mb} MB.")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return content


@router.post("/image", response_model=AnalysisResponse)
async def analyze_image(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Supported image formats: JPG, PNG, WEBP.")

    content = await _read_limited(file)
    from io import BytesIO

    try:
        width, height = validate_image(BytesIO(content))
    except MediaValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # The model integration is intentionally disabled until validated weights exist.
    result = detector.predict_image({"width": width, "height": height})
    return AnalysisResponse(
        status=result.status,
        media_type="image",
        message="Image validated. A trained and evaluated detector is not configured yet.",
        limitations=[
            "File validation is not an authenticity assessment.",
            "No real/fake prediction is available until a detector is trained and evaluated.",
        ],
    )


@router.post("/video", response_model=AnalysisResponse)
async def analyze_video(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in VIDEO_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Supported video formats: MP4, MOV, AVI, MKV.")

    content = await _read_limited(file)
    from io import BytesIO

    temporary_path = write_upload_to_temp(BytesIO(content), suffix)
    try:
        frames = sample_video_frames(
            temporary_path,
            sample_fps=settings.video_sample_fps,
            max_frames=settings.video_max_frames,
            max_seconds=settings.max_video_seconds,
        )
    except MediaValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        temporary_path.unlink(missing_ok=True)

    evidence = [
        EvidenceFrame(timestamp_seconds=timestamp, frame_index=index)
        for index, (timestamp, _) in enumerate(frames)
    ]
    return AnalysisResponse(
        status="model_not_configured",
        media_type="video",
        message=f"Video decoded and {len(frames)} frames sampled. A trained detector is not configured yet.",
        evidence=evidence,
        limitations=[
            "Sampled frames have not been analysed for manipulation.",
            "No authenticity prediction is available until image and video models are validated.",
        ],
    )
