from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_image_upload_reports_model_not_configured():
    buffer = BytesIO()
    Image.new("RGB", (64, 64)).save(buffer, format="PNG")
    response = client.post(
        "/api/v1/analyze/image",
        files={"file": ("sample.png", buffer.getvalue(), "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "model_not_configured"
    assert response.json()["prediction"] == "not_available"


def test_rejects_wrong_image_extension():
    response = client.post(
        "/api/v1/analyze/image",
        files={"file": ("sample.txt", b"not image", "text/plain")},
    )
    assert response.status_code == 415
