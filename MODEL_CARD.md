# Model card — MANTHAN detection pipeline

**Status:** research MVP. No mAP, precision or recall has been measured on a held-out sonar set, so outputs are candidates for human review — not operational or safety decisions.

**Inputs:** PNG / JPEG / TIFF side-scan sonar imagery, any bit depth or channel count. Every image is normalised to 8-bit BGR before inference.

**Models (loaded at startup if available):**

| Source | Type | Loaded from |
| --- | --- | --- |
| Locally trained YOLOv8 detection / segmentation runs | Ultralytics `.pt` | `ml/runs/**/best.pt` (classification runs are skipped) |
| `PINGEcosystem/gv-yolo12` | YOLO12, ONNX | Hugging Face Hub (needs `onnxruntime`, `huggingface_hub`) |
| `rehan9599/drishti-detector` | YOLOv8, PyTorch | Hugging Face Hub |

Detections from all models are merged with cross-model NMS (IoU 0.40). Boxes covering >85% or <0.1% of the image, or sitting on near-black regions (sonar shadow), are discarded.

**Fallback:** if no model is loaded or none fires, an OpenCV heuristic (CLAHE → adaptive threshold → morphology → contour shape rules) proposes up to 3 candidates, marked `DEMO_ENHANCED`.

**Known limits:** dimensions assume ~0.1 m per pixel and coordinates are simulated around a fixed demo anchor (`geolocation_status: "Simulated Demo Coordinate"`). Neither is a real measurement.
