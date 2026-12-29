from io import BytesIO
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, ImageOps, UnidentifiedImageError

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
REQUIRED_UPLOAD = File(...)


async def read_limited(file: UploadFile) -> bytes:
    limit = settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {settings.max_upload_mb} MB.",
        )
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return data


@router.post("/image", response_model=AnalysisResponse)
async def analyze_image(file: UploadFile = REQUIRED_UPLOAD):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Supported image formats: JPG, PNG, WEBP.",
        )

    content = await read_limited(file)
    try:
        validate_image(BytesIO(content))
        with Image.open(BytesIO(content)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.load()
    except (MediaValidationError, UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        detail = str(exc) if isinstance(exc, MediaValidationError) else "Unable to decode image."
        raise HTTPException(status_code=422, detail=detail) from exc

    result = await run_in_threadpool(detector.predict_image, image)
    limitations = [
        "The model score is not a calibrated probability of authenticity.",
        "Detection performance can change across generators, edits, resizing and compression.",
        "This result is decision support, not proof of authenticity or manipulation.",
    ]
    if result.status != "completed":
        limitations.insert(0, "No usable model prediction was produced.")

    return AnalysisResponse(
        status=result.status,
        media_type="image",
        message=result.message,
        prediction=result.prediction,
        score=result.score,
        model_version=result.model_version,
        limitations=limitations,
    )


@router.post("/video", response_model=AnalysisResponse)
async def analyze_video(file: UploadFile = REQUIRED_UPLOAD):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Supported video formats: MP4, MOV, AVI, MKV.",
        )

    temporary = write_upload_to_temp(await read_limited(file), suffix)
    try:
        frames = await run_in_threadpool(
            sample_video_frames,
            temporary,
            settings.video_sample_fps,
            settings.video_max_frames,
            settings.max_video_seconds,
        )
    except MediaValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        temporary.unlink(missing_ok=True)

    evidence = [
        EvidenceFrame(timestamp_seconds=frame.timestamp_seconds, frame_index=frame.frame_index)
        for frame in frames
    ]
    return AnalysisResponse(
        status="model_not_configured",
        media_type="video",
        message=(
            f"Video decoded and {len(frames)} frames sampled. "
            "Video inference has not been configured yet."
        ),
        evidence=evidence,
        limitations=[
            "Sampled frames have not been analysed.",
            "No video authenticity prediction is currently available.",
        ],
    )
