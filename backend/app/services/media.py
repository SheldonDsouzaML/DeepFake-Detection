from __future__ import annotations

import tempfile
from pathlib import Path
from typing import BinaryIO

import cv2
from PIL import Image, UnidentifiedImageError

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_VIDEO_TYPES = {"video/mp4", "video/quicktime", "video/x-msvideo"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


class MediaValidationError(ValueError):
    pass


def validate_image(stream: BinaryIO) -> tuple[int, int]:
    try:
        with Image.open(stream) as image:
            image.verify()
        stream.seek(0)
        with Image.open(stream) as image:
            width, height = image.size
            if width < 32 or height < 32:
                raise MediaValidationError("Image dimensions are too small.")
            if width * height > 40_000_000:
                raise MediaValidationError("Image exceeds the 40-megapixel safety limit.")
            return width, height
    except (UnidentifiedImageError, OSError) as exc:
        raise MediaValidationError("Uploaded file is not a valid supported image.") from exc


def sample_video_frames(
    video_path: str | Path,
    sample_fps: float = 1.0,
    max_frames: int = 120,
    max_seconds: int = 300,
) -> list[tuple[float, object]]:
    """Return sampled BGR frames as (timestamp_seconds, frame).

    Sampling is deterministic and bounded. The returned frames are in memory;
    callers should avoid retaining them longer than required.
    """
    if sample_fps <= 0 or max_frames <= 0 or max_seconds <= 0:
        raise ValueError("Sampling limits must be positive.")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise MediaValidationError("Unable to decode video. Check its format and codec.")

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if fps <= 0 or frame_count <= 0:
            raise MediaValidationError("Video metadata is unavailable or invalid.")

        duration = frame_count / fps
        if duration > max_seconds:
            raise MediaValidationError(f"Video exceeds the {max_seconds}-second limit.")

        interval = max(1, round(fps / sample_fps))
        samples: list[tuple[float, object]] = []
        frame_index = 0
        while len(samples) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % interval == 0:
                samples.append((frame_index / fps, frame))
            frame_index += 1
        return samples
    finally:
        capture.release()


def write_upload_to_temp(upload: BinaryIO, suffix: str) -> Path:
    """Persist a validated upload to a temporary file for OpenCV decoding."""
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
        upload.seek(0)
        while chunk := upload.read(1024 * 1024):
            temporary.write(chunk)
        return Path(temporary.name)
