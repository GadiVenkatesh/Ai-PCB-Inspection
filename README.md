---
title: AI PCB Inspection
emoji: 🔬
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# AI PCB Inspection

AI-assisted visual inspection starter for printed circuit boards.

## MVP status
This repository contains a runnable upload-and-inspection web app, a FastAPI backend, image validation/preprocessing, optional YOLO inference, annotated image output, and a JSON inspection response.

**Important:** No trained PCB weights or verified dataset are included. Until you add a trained model at `backend/weights/best.pt`, the app reports that AI inference is not configured. It never invents defect detections or labels a board as passed without a model.

## Free-first stack
- Python 3.11+
- FastAPI + Uvicorn
- OpenCV + Pillow
- Ultralytics YOLO (review its AGPL-3.0 / enterprise licensing before commercial distribution)
- PyTorch
- HTML/CSS/JavaScript frontend served by FastAPI
- pytest
- Docker

Optional later: Supabase (Postgres/auth/storage), Next.js, Roboflow annotation, GitHub Actions.

## Run locally
```bash
cd backend
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000. API docs: http://127.0.0.1:8000/docs

## Train the PCB AI model
Follow the end-to-end guide in [docs/AI_MODEL_TRAINING.md](docs/AI_MODEL_TRAINING.md). It uses the research-only DeepPCB benchmark, converts its annotations to YOLO format, fine-tunes a nano detector, and evaluates on the held-out test split. Training has not been run and no trained weights are committed by this change.\n\n## Enable model inference\n1. Train or obtain a PCB defect detection model with labels appropriate to your inspection use case.
2. Put the weights at `backend/weights/best.pt` (or set `PCB_MODEL_PATH`).
3. Install the optional inference dependencies from requirements.
4. Restart the API. The health endpoint reports whether a model is loaded.

Predictions include class, confidence, and bounding boxes. The pass/fail threshold is configurable with `PCB_CONFIDENCE_THRESHOLD`; validate it against a held-out, board-level test set before operational use.

## API
- `GET /api/health` — service and model readiness
- `POST /api/inspect` — multipart image upload; returns detections and annotated image URL
- `GET /api/inspections/{inspection_id}/image` — annotated image

## Dataset and evaluation
Use legally accessible datasets such as DeepPCB as research starting points. Inspect dataset terms, label definitions, image conditions and train/validation/test splits. Split by original PCB/sample, not near-duplicate crops, to reduce leakage. Report precision, recall, mAP50, mAP50-95, false-positive rate and inference latency.

## Limitations and safety
This is visual defect screening, not electrical continuity testing. An image cannot conclusively establish open/short circuits. Camera calibration, controlled lighting, board alignment, reference design data and real production samples are needed for reliable inspection. Human review is required before rejecting production boards.

## License
No project license has been selected yet. Add one before accepting external contributions or distributing the project.
