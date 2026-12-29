from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import cv2
from PIL import Image, UnidentifiedImageError


class MediaValidationError(ValueError):
    """Raised when uploaded media cannot be safely decoded or validated."""


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


@dataclass(frozen=True)
class SampledVideoFrame:
    timestamp_seconds: float
    frame_index: int
    image: object


def validate_image(stream: BinaryIO) -> tuple[int, int]:
    try:
        with Image.open(stream) as image:
            image.verify()
        stream.seek(0)
        with Image.open(stream) as image:
            if image.format not in SUPPORTED_IMAGE_FORMATS:
                raise MediaValidationError("Image content must be JPEG, PNG or WEBP.")
            width, height = image.size
            if width < 32 or height < 32:
                raise MediaValidationError("Image dimensions are too small.")
            if width * height > 40_000_000:
                raise MediaValidationError("Image exceeds the 40-megapixel safety limit.")
            return width, height
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise MediaValidationError(
            "Uploaded file is not a valid supported image."
        ) from exc


def sample_video_frames(
    video_path: str | Path,
    sample_fps: float = 1.0,
    max_frames: int = 120,
    max_seconds: int = 300,
) -> list[SampledVideoFrame]:
    if sample_fps <= 0 or max_frames <= 0 or max_seconds <= 0:
        raise ValueError("Sampling limits must be positive.")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise MediaValidationError("Unable to decode video. Check format and codec.")

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if fps <= 0 or count <= 0:
            raise MediaValidationError("Video metadata is unavailable or invalid.")
        if count / fps > max_seconds:
            raise MediaValidationError(f"Video exceeds the {max_seconds}-second limit.")

        interval = max(1, round(fps / sample_fps))
        samples = []
        index = 0
        while len(samples) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if index % interval == 0:
                samples.append(
                    SampledVideoFrame(
                        timestamp_seconds=index / fps,
                        frame_index=index,
                        image=frame,
                    )
                )
            index += 1
        return samples
    finally:
        capture.release()


def write_upload_to_temp(content: bytes, suffix: str) -> Path:
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
        temporary.write(content)
        return Path(temporary.name)
