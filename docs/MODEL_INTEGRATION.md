# Model integration

The FastAPI backend loads YOLO weights from `backend/weights/best.pt` by default. The trained weight file is intentionally excluded from Git by `.gitignore`; do not commit model binaries to the source repository.

## Install the model locally

1. Download the project's `best.pt` smoke-test artifact.
2. Copy it to `backend/weights/best.pt` from the repository root.

PowerShell:

```powershell
New-Item -ItemType Directory -Force backend/weights | Out-Null
Copy-Item "$HOME/Downloads/best.pt" "backend/weights/best.pt" -Force
```

3. Build the Docker image from the repository root. The Dockerfile installs CPU-only PyTorch, Ultralytics, and copies `backend/weights` into the image:

```bash
docker build -t ai-pcb-inspection .
docker run --rm -p 7860:7860 ai-pcb-inspection
```

4. Check `http://localhost:7860/api/health`. It should report `model_ready: true`.

For a local Python run instead of Docker:

```bash
pip install -r backend/requirements.txt
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r backend/requirements-ai.txt
PYTHONPATH=backend uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 7860
```

## Smoke-test model limitations

The currently generated checkpoint was trained for only 1 epoch on 24 training images and evaluated on 8 validation images. Its validation mAP50 was approximately 0.00268. It is suitable only to verify that model loading and the inference endpoint are wired correctly; it is **not** suitable for defect decisions, production use, or accuracy claims. Train and validate a proper model on representative data before relying on predictions.

The DeepPCB dataset terms and Ultralytics licensing must be reviewed before commercial deployment. Visual predictions do not prove electrical continuity or establish that a PCB is electrically safe.
