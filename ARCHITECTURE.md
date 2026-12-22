# Architecture

`frontend/` is the React inspection workstation. `backend/` validates uploads, exposes the local API and exports reports. `ml/` owns preprocessing, inference and training. Detections are held in memory for the session; a persistent store is future work.

Analysis: validated upload → OpenCV decode → normalise to 8-bit BGR → YOLO / ONNX models (or OpenCV heuristic fallback) → cross-model NMS → simulated geolocation → human review → JSON / CSV report.

Each detection carries `inference_mode` (`YOLOv8_AI`, `ONNX_AI`, `DEMO_ENHANCED`, `CLEAN_SCAN` or `BLANK_SCAN`), so the UI and reports always show where a result came from.
