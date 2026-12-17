from io import BytesIO

import pytest
from PIL import Image

from backend.app.services.media import MediaValidationError, validate_image


def test_validate_image_accepts_valid_png():
    buffer = BytesIO()
    Image.new("RGB", (128, 128), color="white").save(buffer, format="PNG")
    buffer.seek(0)
    assert validate_image(buffer) == (128, 128)


def test_validate_image_rejects_invalid_content():
    with pytest.raises(MediaValidationError):
        validate_image(BytesIO(b"not an image"))
