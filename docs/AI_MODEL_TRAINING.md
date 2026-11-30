# Training a PCB defect detector

This repository includes a reproducible fine-tuning path for a small Ultralytics YOLO detector using the **DeepPCB** research dataset.

## Model and classes

- Model starting point: `yolo26n.pt` (nano object detector; pretrained weights are fine-tuned on PCB examples).
- Task: bounding-box object detection, not electrical testing.
- Classes: `open`, `short`, `mousebite`, `spur`, `copper`, `pin-hole`.

DeepPCB contains 1,500 aligned template/test image pairs and six annotated visible defect categories. The source dataset states that it is for research use only. Do not use it for commercial purposes unless you have separately confirmed the applicable rights.

Dataset source: https://github.com/tangsanli5201/DeepPCB

## Train (recommended: Google Colab with a GPU runtime)

1. Open a new Google Colab notebook and select **Runtime → Change runtime type → T4 GPU** (if available).
2. Clone this repository and install dependencies:

   ```bash
   git clone https://github.com/GadiVenkatesh/Ai-PCB-Inspection.git
   cd Ai-PCB-Inspection
   pip install -r backend/requirements.txt
   pip install -r backend/requirements-ai.txt
   ```

3. Run training:

   ```bash
   python scripts/train_pcb.py --epochs 80 --imgsz 640 --batch 8
   ```

   The script clones DeepPCB, converts its original `x1,y1,x2,y2,class_id` labels to normalized YOLO labels, makes a deterministic train/validation split from `trainval.txt`, trains the model, then evaluates against the dataset's separate `test.txt` split.

4. Download `runs/pcb-defect-yolo/weights/best.pt` from the Colab file browser. Keep this model artifact private until you have checked its size, provenance, and licensing.

For a smaller first run, use `--epochs 5 --batch 4` to verify the pipeline. This is only a smoke test, not a useful accuracy claim.

## Connect trained weights to FastAPI

The backend already loads a YOLO model from `PCB_MODEL_PATH` (default: `backend/weights/best.pt`). Place your trained `best.pt` at that path, or set `PCB_MODEL_PATH` to the mounted model file before starting Uvicorn.

Install the optional inference dependencies with:

```bash
pip install -r backend/requirements-ai.txt
```

Then start the API from the repository root:

```bash
PYTHONPATH=backend uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 7860
```

Check `GET /api/health`; it should report `model_ready: true`. Upload a held-out PCB image to `POST /api/inspect` and review the annotated result.

## Important limitations

- GitHub Pages hosts only the static demo; it cannot run FastAPI or load server-side PyTorch weights. The live GitHub Pages URL therefore remains a preview UI, not AI inference.
- The FastAPI backend must be deployed separately to a Python-capable host with the model weights mounted. Do not put large model weights or secrets in Git.
- A detection means the model found a visual pattern resembling one of the six dataset classes. It does not prove electrical continuity, shorts, or overall board safety.
- Do not label an image “PASS” merely because zero boxes were returned. Zero detections means **no defects detected by this model at its current threshold**, not a verified defect-free PCB.
- Evaluate precision, recall, mAP50, mAP50-95, false positives, and false negatives on representative images from the actual camera, board types, lighting, and production process before operational use.
- DeepPCB is a research benchmark with aligned 640×640 crops and manually augmented defects; performance may not transfer to arbitrary whole-board photographs.
- Review Ultralytics licensing (AGPL-3.0 / Enterprise) before commercial deployment: https://www.ultralytics.com/license
