from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import gradio as gr
import spaces
import numpy as np
from PIL import Image

MODEL_PATH = Path(os.getenv("PCB_MODEL_PATH", "best.pt"))
CONFIDENCE = float(os.getenv("PCB_CONFIDENCE_THRESHOLD", "0.35"))
MODEL_QUALITY = os.getenv("PCB_MODEL_QUALITY", "demo").strip().lower()
_model = None
_model_error: str | None = None


def get_model():
    global _model, _model_error
    if _model is not None:
        return _model
    if not MODEL_PATH.is_file():
        _model_error = f"Model weights not found at {MODEL_PATH}. Upload best.pt to this Space."
        return None
    try:
        from ultralytics import YOLO
        _model = YOLO(str(MODEL_PATH))
        _model_error = None
        return _model
    except Exception as exc:
        _model_error = f"Could not load model: {exc}"
        return None


def health() -> dict[str, Any]:
    model = get_model()
    return {
        "model_ready": model is not None,
        "model_path": str(MODEL_PATH),
        "model_quality": MODEL_QUALITY,
        "message": "Model loaded" if model else (_model_error or "Model unavailable"),
    }


@spaces.GPU(duration=30)
def inspect_pcb(image: Image.Image | None):
    if image is None:
        raise gr.Error("Upload a PCB image first.")
    if image.width < 64 or image.height < 64:
        raise gr.Error("Image must be at least 64 x 64 pixels.")
    if image.width * image.height > 25_000_000:
        raise gr.Error("Image is too large. Maximum supported size is 25 megapixels.")

    model = get_model()
    if model is None:
        raise gr.Error(_model_error or "AI model is not configured.")

    # ZeroGPU allocates a GPU for this decorated function only.
    model.to("cuda")
    rgb = np.asarray(image.convert("RGB"))
    results = model.predict(source=rgb, conf=CONFIDENCE, verbose=False)
    result = results[0]
    annotated = Image.fromarray(result.plot()[:, :, ::-1])

    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0])
            detections.append({
                "defect": str(result.names.get(class_id, class_id)),
                "confidence": round(float(box.conf[0]), 4),
                "bounding_box_xyxy": [
                    round(float(value), 2) for value in box.xyxy[0].tolist()
                ],
            })

    payload = {
        "status": "REVIEW_REQUIRED" if detections else "NO_DEFECTS_DETECTED",
        "detections": detections,
        "detection_count": len(detections),
        "image_size": {"width": image.width, "height": image.height},
        "model_quality": MODEL_QUALITY,
        "warning": (
            "Demo model output only. A no-detection result does not prove a PCB is defect-free. "
            "Do not use this result to accept or reject production boards."
        ),
    }
    return annotated, payload


with gr.Blocks(title="AI PCB Inspection", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# AI PCB Inspection\n"
        "Upload a clear PCB image for AI-assisted visual defect screening.\n\n"
        "**Demo only:** predictions require human review and are not electrical tests."
    )
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="PCB image")
            run_button = gr.Button("Inspect PCB", variant="primary")
        with gr.Column():
            output_image = gr.Image(type="pil", label="Annotated inspection")
            output_json = gr.JSON(label="Inspection results")
    status = gr.JSON(label="Model health", value=health())
    run_button.click(
        fn=inspect_pcb,
        inputs=input_image,
        outputs=[output_image, output_json],
    )
    gr.Markdown(
        "A visual model cannot conclusively establish electrical continuity, "
        "short circuits, or overall board safety. Validate on representative "
        "held-out images before making any inspection decision."
    )

if __name__ == "__main__":
    demo.launch()
