from io import BytesIO

import pytest
from PIL import Image

from backend.app.services.media import MediaValidationError, validate_image


def test_valid_png():
    buffer = BytesIO()
    Image.new("RGB", (128, 128), color="white").save(buffer, format="PNG")
    buffer.seek(0)
    assert validate_image(buffer) == (128, 128)


def test_invalid_image():
    with pytest.raises(MediaValidationError):
        validate_image(BytesIO(b"not an image"))


def test_too_small_image_is_rejected():
    buffer = BytesIO()
    Image.new("RGB", (16, 16)).save(buffer, format="PNG")
    buffer.seek(0)
    with pytest.raises(MediaValidationError, match="too small"):
        validate_image(buffer)


def test_image_format_is_checked_from_content_not_extension():
    buffer = BytesIO()
    Image.new("RGB", (64, 64)).save(buffer, format="BMP")
    buffer.seek(0)
    with pytest.raises(MediaValidationError, match="content must be"):
        validate_image(buffer)
