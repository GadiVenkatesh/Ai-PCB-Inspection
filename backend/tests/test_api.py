from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


def make_png(width: int = 128, height: int = 128) -> bytes:
    image = Image.new("RGB", (width, height), color=(30, 120, 80))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_endpoint():
    response = TestClient(app).get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "model_ready" in response.json()
    assert response.json()["model_quality"] in {"smoke_test", "validated"}
    if response.json()["model_quality"] == "smoke_test":
        assert "Smoke-test checkpoint" in response.json()["model_warning"]


def test_rejects_unsupported_content_type():
    response = TestClient(app).post(
        "/api/inspect",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 415


def test_rejects_invalid_image_bytes():
    response = TestClient(app).post(
        "/api/inspect",
        files={"file": ("broken.png", b"not really a png", "image/png")},
    )
    assert response.status_code == 400


def test_valid_image_is_accepted_without_model():
    response = TestClient(app).post(
        "/api/inspect",
        files={"file": ("pcb.png", make_png(), "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["image"] == {"width": 128, "height": 128}
    assert body["status"] in {"MODEL_NOT_CONFIGURED", "REVIEW_REQUIRED", "NO_DEFECTS_DETECTED"}
