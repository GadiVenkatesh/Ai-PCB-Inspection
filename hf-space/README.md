---
title: AI PCB Inspection Demo
emoji: 🔬
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
---

# AI PCB Inspection Demo

Upload a PCB image to run YOLO visual defect screening.

## Add model weights

Upload a trained `best.pt` file to the root of this Space repository. Do not commit model weights to the main GitHub source repository.

The app reads `best.pt` by default. To use another path, configure the Space variable `PCB_MODEL_PATH`.

Optional Space variables:

- `PCB_CONFIDENCE_THRESHOLD`: default `0.35`
- `PCB_MODEL_QUALITY`: default `demo`

## Hardware

Select ZeroGPU in the Space hardware settings if your account is eligible. This application currently runs inference synchronously and is intended for small demonstrations.

## Safety

This is an educational visual-screening demo. No detections does not prove that a PCB is defect-free. Image-only predictions cannot establish electrical continuity or conclusively diagnose electrical shorts. Human review is required.
