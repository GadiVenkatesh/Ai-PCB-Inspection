# Free PCB AI demo deployment

This repository now includes a standalone Hugging Face Gradio Space in `hf-space/`. Keep GitHub Pages as the public landing page and use the Space for model inference.

## 1. Train the model in Google Colab

Open the ready-to-run [Colab training notebook](https://colab.research.google.com/github/GadiVenkatesh/Ai-PCB-Inspection/blob/feature/free-huggingface-demo/notebooks/AI_PCB_Inspection_Train.ipynb) and select a GPU runtime if available. It clones the project, installs dependencies, trains the detector, and downloads `best.pt`. Alternatively, follow the manual commands below:

```python
!git clone https://github.com/GadiVenkatesh/Ai-PCB-Inspection.git
%cd Ai-PCB-Inspection
!pip install -r backend/requirements.txt
!pip install -r backend/requirements-ai.txt
!python scripts/train_pcb.py --epochs 80 --imgsz 640 --batch 8
```

The script is documented in `docs/AI_MODEL_TRAINING.md`. A short run (for example 5 epochs) only checks that the pipeline runs; it is not an accuracy validation.

Download the resulting `best.pt` from the Colab file browser. The documented output path is `runs/pcb-defect-yolo/weights/best.pt`; if Ultralytics reports another run directory, locate the actual `weights/best.pt` in the training output.

## 2. Create the Hugging Face Space

1. Sign in at https://huggingface.co/spaces.
2. Create a new Space named `pcb-inspection-ai`.
3. Choose the Gradio SDK and a public or private visibility appropriate for your demo.
4. Choose ZeroGPU only if it is offered to your account. Availability and quotas are account-dependent; do not select paid hardware if the requirement is free.
5. Copy the contents of this repository's `hf-space/` directory into the Space repository.

## 3. Upload the model

Upload the trained `best.pt` to the root of the Hugging Face Space repository. Do not add large weights to GitHub Pages or the main source repository. If the file is too large for the browser uploader, use the Hugging Face CLI with your own account login.

The app expects `best.pt` at the Space root. Set Space variables only if you need a custom model path or confidence threshold.

## 4. Verify the Space

Wait for the Space build to finish. Open the Space, upload a held-out PCB test image, and check:

- annotated image appears;
- each detection includes a class and confidence;
- JSON output includes bounding-box coordinates;
- no-detection results are displayed as `NO_DEFECTS_DETECTED`, never as a verified PASS.

## 5. Connect GitHub Pages

After the Space is running, add an iframe to the existing GitHub Pages page, replacing the URL with the actual Space URL:

```html
<iframe
  src="https://YOUR-HF-USERNAME-pcb-inspection-ai.hf.space"
  title="AI PCB Inspection demo"
  width="100%"
  height="850"
  style="border:0;border-radius:12px"
  loading="lazy"
  allow="accelerometer; camera; clipboard-read; clipboard-write"
></iframe>
```

Alternatively, link to the Space in a new tab. The iframe is the simplest way to demonstrate the working AI without exposing API credentials or adding CORS configuration.

## Important limitations

- GitHub Pages cannot execute Python, FastAPI, PyTorch or YOLO. Inference runs in the separate Hugging Face Space.
- A free ZeroGPU Space is subject to account eligibility, queueing, usage limits and sleeping/availability behavior. Do not promise always-on inference.
- The DeepPCB dataset is for research use. Review dataset terms before redistributing weights or using the model commercially.
- A small demo dataset/model is not sufficient for production inspection. Evaluate precision, recall, mAP, false positives and false negatives on representative held-out boards.
- A visual model cannot verify electrical continuity or definitively establish electrical short circuits. Human review is required.
