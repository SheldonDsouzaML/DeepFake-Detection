from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"


def test_image_validation_does_not_claim_prediction():
    buffer = BytesIO()
    Image.new("RGB", (64, 64)).save(buffer, format="PNG")
    response = client.post(
        "/api/v1/analyze/image",
        files={"file": ("sample.png", buffer.getvalue(), "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "model_not_configured"
    assert response.json()["prediction"] == "not_available"


def test_wrong_extension_rejected():
    response = client.post(
        "/api/v1/analyze/image",
        files={"file": ("sample.txt", b"not image", "text/plain")},
    )
    assert response.status_code == 415


def test_mismatched_image_extension_rejected():
    buffer = BytesIO()
    Image.new("RGB", (64, 64)).save(buffer, format="BMP")
    response = client.post(
        "/api/v1/analyze/image",
        files={"file": ("sample.png", buffer.getvalue(), "image/png")},
    )
    assert response.status_code == 422


def test_cors_is_configured_from_environment_settings():
    response = client.options(
        "/api/v1/analyze/image",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
