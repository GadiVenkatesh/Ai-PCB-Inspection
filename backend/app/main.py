from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
UPLOADS = ROOT / "uploads"
OUTPUTS = ROOT / "outputs"
WEIGHTS = Path(os.getenv("PCB_MODEL_PATH", str(ROOT / "weights" / "best.pt")))
MAX_BYTES = int(os.getenv("PCB_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
CONFIDENCE = float(os.getenv("PCB_CONFIDENCE_THRESHOLD", "0.35"))
MODEL_QUALITY = os.getenv("PCB_MODEL_QUALITY", "smoke_test").strip().lower()
ALLOWED = {"image/jpeg", "image/png", "image/webp"}

for folder in (UPLOADS, OUTPUTS, STATIC):
    folder.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="AI PCB Inspection", version="0.1.0",
              description="AI-assisted visual PCB defect inspection API")
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_model = None
_model_error: str | None = None


def load_model() -> None:
    global _model, _model_error
    if not WEIGHTS.exists():
        _model_error = f"Model weights not found: {WEIGHTS}"
        return
    try:
        from ultralytics import YOLO
        _model = YOLO(str(WEIGHTS))
        _model_error = None
    except Exception as exc:  # model startup must not prevent the UI from loading
        _model_error = str(exc)


@app.on_event("startup")
def startup() -> None:
    load_model()


@app.get("/", response_class=HTMLResponse)
def home() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_ready": _model is not None,
        "model_path": str(WEIGHTS),
        "model_message": "Model loaded" if _model else (_model_error or "Model unavailable"),
        "model_quality": MODEL_QUALITY,
        "model_warning": (
            "Smoke-test checkpoint only; do not use detections to accept or reject PCBs."
            if MODEL_QUALITY == "smoke_test" else None
        ),
    }


@app.post("/api/inspect")
async def inspect_pcb(file: UploadFile = File(...)) -> dict[str, Any]:
    if file.content_type not in ALLOWED:
        raise HTTPException(415, "Upload a JPEG, PNG, or WebP image.")
    raw = await file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, f"Image exceeds {MAX_BYTES // (1024 * 1024)} MB limit.")
    if not raw:
        raise HTTPException(400, "The uploaded image is empty.")

    image_array = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image_array is None:
        raise HTTPException(400, "Could not decode this image.")
    height, width = image_array.shape[:2]
    if width < 64 or height < 64:
        raise HTTPException(400, "Image must be at least 64 x 64 pixels.")

    inspection_id = str(uuid.uuid4())
    source_path = UPLOADS / f"{inspection_id}.jpg"
    output_path = OUTPUTS / f"{inspection_id}.jpg"
    cv2.imwrite(str(source_path), image_array)

    if _model is None:
        return {
            "inspection_id": inspection_id,
            "status": "MODEL_NOT_CONFIGURED",
            "message": "Image validated successfully, but no trained PCB model is installed. Add weights at backend/weights/best.pt to enable AI predictions.",
            "image": {"width": width, "height": height},
            "detections": [],
            "annotated_image_url": None,
        }

    try:
        results = _model.predict(source=image_array, conf=CONFIDENCE, verbose=False)
        result = results[0]
        detections = []
        annotated = image_array.copy()
        names = result.names
        if result.boxes is not None:
            for box in result.boxes:
                coords = [round(float(v), 2) for v in box.xyxy[0].tolist()]
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                label = str(names.get(class_id, class_id))
                detections.append({
                    "class_id": class_id,
                    "label": label,
                    "confidence": round(confidence, 4),
                    "bbox_xyxy": coords,
                })
                x1, y1, x2, y2 = map(int, coords)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (30, 70, 230), 2)
                cv2.putText(annotated, f"{label} {confidence:.2f}",
                            (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (30, 70, 230), 2)
        cv2.imwrite(str(output_path), annotated)
        return {
            "inspection_id": inspection_id,
            "status": "REVIEW_REQUIRED" if detections else "NO_DEFECTS_DETECTED",
            "message": ("Smoke-test model output only; do not use it to accept or reject boards." if MODEL_QUALITY == "smoke_test" else "AI screening output is advisory. Validate model performance before making decisions."),
            "model_quality": MODEL_QUALITY,
            "image": {"width": width, "height": height},
            "detections": detections,
            "annotated_image_url": f"/api/inspections/{inspection_id}/image",
        }
    except Exception as exc:
        raise HTTPException(500, f"Inference failed: {exc}") from exc


@app.get("/api/inspections/{inspection_id}/image")
def annotated_image(inspection_id: str) -> FileResponse:
    # UUID validation prevents path traversal.
    try:
        safe_id = str(uuid.UUID(inspection_id))
    except ValueError as exc:
        raise HTTPException(400, "Invalid inspection ID.") from exc
    path = OUTPUTS / f"{safe_id}.jpg"
    if not path.exists():
        raise HTTPException(404, "Annotated image not found.")
    return FileResponse(path, media_type="image/jpeg")
