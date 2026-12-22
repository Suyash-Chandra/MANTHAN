"""Inference engine — loads YOLO detection/segmentation models and falls back to
enhanced OpenCV heuristics when no weights are present.

IMPORTANT: Classification models (marine-pulse) are explicitly excluded because
they have no bounding-box head and crash the detection pipeline."""
from __future__ import annotations
import hashlib
from typing import Any
from pathlib import Path
import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "ml" / "runs"

# Only load detection and segmentation models — NOT classification models
EXCLUDED_MODEL_TAGS = {"marine-pulse-classification"}


def _find_all_weights() -> list[Path]:
    """Return every best.pt under ml/runs, sorted newest-first.
    Excludes classification models that have no detection head."""
    if not RUNS_DIR.exists():
        return []
    found = list(RUNS_DIR.rglob("best.pt"))
    # Filter out classification models
    valid = []
    for p in found:
        run_name = p.parent.parent.parent.name
        if any(excl in run_name for excl in EXCLUDED_MODEL_TAGS):
            print(f"[MANTHAN] Skipping classification model: {run_name}")
            continue
        valid.append(p)
    valid.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return valid


def _to_bgr8(image: np.ndarray) -> np.ndarray:
    """Normalise any decoded image to 8-bit, 3-channel BGR.

    Side-scan sonar exports are often 16-bit or single-channel TIFFs, but
    Canny, CLAHE, cvtColor(BGR2RGB) and the YOLO/ONNX models all expect
    8-bit BGR. Without this, a 16-bit TIFF crashed the whole request."""
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    return image


def _is_blank_image(gray: np.ndarray) -> bool:
    """Return True if the image is essentially blank/featureless.
    Checks mean brightness, standard deviation, and edge density."""
    mean_val = np.mean(gray)
    std_val = np.std(gray)
    # Only flag truly featureless images (solid black/white)
    if std_val < 5:
        return True
    # Check edge density — only truly blank images
    edges = cv2.Canny(gray, 30, 100)
    edge_ratio = np.count_nonzero(edges) / edges.size
    if edge_ratio < 0.001:
        return True
    return False


def _compute_iou(box_a: list[int], box_b: list[int]) -> float:
    """Compute Intersection over Union between two [x1,y1,x2,y2] boxes."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / (area_a + area_b - inter)


def _cross_model_nms(detections: list[dict[str, Any]], iou_thresh: float = 0.40) -> list[dict[str, Any]]:
    """Merge overlapping detections from multiple models.
    When two boxes overlap above iou_thresh, keep the highest-confidence one.
    This prevents the same real object from appearing N times (one per model)."""
    if len(detections) <= 1:
        return detections
    # Sort by confidence descending — best detections survive
    ranked = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    keep: list[dict[str, Any]] = []
    for det in ranked:
        dominated = False
        for kept in keep:
            if _compute_iou(det["bbox"], kept["bbox"]) > iou_thresh:
                dominated = True
                break
        if not dominated:
            keep.append(det)
    return keep


class SonarDetector:
    def __init__(self, model_path: str | None = None, demo_mode: bool = True):
        self.model_path = model_path
        self.demo_mode = demo_mode
        self.yolo_models: list[tuple[str, Any]] = []   # (label, model)
        self.onnx_models: list[tuple[str, Any, list[str]]] = []  # (label, session, class_names)
        self.model_name = "MANTHAN Heuristic Engine 0.3"
        self.inference_mode = "DEMO_SYNTHETIC"

        weights = _find_all_weights()
        if weights:
            try:
                from ultralytics import YOLO
                for w in weights:
                    tag = w.parent.parent.parent.name
                    model = YOLO(str(w))
                    self.yolo_models.append((tag, model))
                    print(f"[MANTHAN] Loaded: {tag}  →  {w}")
                if self.yolo_models:
                    self.model_name = f"YOLOv8 Multi-Model ({len(self.yolo_models)} models)"
                    self.inference_mode = "YOLOv8_AI"
            except Exception as exc:
                print(f"[MANTHAN] YOLO load failed: {exc}")
                
        # Try loading the ONNX YOLO12 model
        try:
            from huggingface_hub import hf_hub_download
            import onnxruntime as ort
            print("[MANTHAN] Downloading/Loading YOLO12 ONNX model...")
            onnx_path = hf_hub_download(repo_id="PINGEcosystem/gv-yolo12", filename="weights.onnx")
            session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            self.onnx_models.append(("gv-yolo12", session, ["CRAB POT / DEBRIS"])) # Assuming class 0 is crab pot
            print(f"[MANTHAN] Loaded ONNX model: gv-yolo12")
            if self.onnx_models:
                total_models = len(self.yolo_models) + len(self.onnx_models)
                self.model_name = f"MANTHAN Multi-Model ({total_models} models)"
                self.inference_mode = "MULTI_AI"
        except Exception as exc:
            print(f"[MANTHAN] ONNX load failed: {exc}")
            
        # Try loading the Hugging Face PyTorch YOLO model (drishti-detector)
        try:
            from huggingface_hub import hf_hub_download
            from ultralytics import YOLO
            print("[MANTHAN] Downloading/Loading Drishti Detector PyTorch model...")
            pt_path = hf_hub_download(repo_id="rehan9599/drishti-detector", filename="best_detector.pt")
            model = YOLO(pt_path)
            self.yolo_models.append(("drishti-detector", model))
            print(f"[MANTHAN] Loaded Hugging Face model: drishti-detector")
            
            total_models = len(self.yolo_models) + len(self.onnx_models)
            self.model_name = f"MANTHAN Multi-Model ({total_models} models)"
            self.inference_mode = "MULTI_AI"
        except Exception as exc:
            print(f"[MANTHAN] Drishti Detector load failed: {exc}")

    # ------------------------------------------------------------------ #
    #  Main entry point                                                    #
    # ------------------------------------------------------------------ #
    @property
    def models_loaded(self) -> int:
        return len(self.yolo_models) + len(self.onnx_models)

    def predict(self, image: np.ndarray, image_identity: str) -> list[dict[str, Any]]:
        image = _to_bgr8(image)

        # --- BLANK IMAGE GUARD ---
        gray_check = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if _is_blank_image(gray_check):
            return [{
                "detection_id": f"SCAN-{image_identity[:6]}",
                "class_name": "NO ANOMALY DETECTED",
                "confidence": 0.0,
                "anomaly_score": 0,
                "priority": "NONE",
                "bbox": [0, 0, 0, 0],
                "estimated_dimensions": "N/A",
                "shadow_length_px": 0,
                "shadow_direction": "None",
                "_inference_meta": {
                    "mode": "BLANK_SCAN",
                    "version": self.model_name,
                },
            }]

        detections: list[dict[str, Any]] = []
        # Shared by the YOLO and ONNX passes. It used to be set only inside the
        # YOLO branch, so with no YOLO models loaded the ONNX pass raised
        # NameError and every ONNX detection was silently dropped.
        det_idx = 0

        # ---------- YOLO pass (run EVERY loaded model) ----------
        if self.yolo_models:
            for tag, model in self.yolo_models:
                try:
                    # Higher confidence threshold = fewer false positives
                    results = model(image, conf=0.20, iou=0.45, verbose=False)[0]

                    if not hasattr(results, 'boxes') or results.boxes is None:
                        continue

                    for box in results.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0].cpu().numpy())
                        cls_idx = int(box.cls[0].cpu().numpy())
                        cls_name = results.names[cls_idx].upper()

                        w_px = x2 - x1
                        h_px = y2 - y1

                        # Skip detections that cover >85% of the image (likely false positive)
                        img_h, img_w = image.shape[:2]
                        box_area = w_px * h_px
                        img_area = img_h * img_w
                        if box_area > img_area * 0.85:
                            continue

                        # Skip tiny noise detections (<0.1% of image)
                        if box_area < img_area * 0.001:
                            continue

                        # --- Dark Area / Shadow Guard ---
                        # Sonar anomalies are highly reflective (bright). If the AI predicts
                        # a bounding box over a pure black area/shadow, it's a false positive.
                        x1_int, y1_int, x2_int, y2_int = int(x1), int(y1), int(x2), int(y2)
                        x1_int, y1_int = max(0, x1_int), max(0, y1_int)
                        x2_int, y2_int = min(img_w, x2_int), min(img_h, y2_int)
                        if x2_int > x1_int and y2_int > y1_int:
                            crop = gray_check[y1_int:y2_int, x1_int:x2_int]
                            if np.mean(crop) < 30:  # Box is almost purely black/dark grey
                                continue

                        detections.append({
                            "detection_id": f"YOLO-{image_identity[:4]}-{det_idx}",
                            "class_name": cls_name,
                            "confidence": round(conf, 4),
                            "anomaly_score": int(conf * 100),
                            "priority": "CRITICAL" if conf > 0.6 else ("HIGH" if conf > 0.4 else "MEDIUM"),
                            "bbox": [int(x1), int(y1), int(x2), int(y2)],
                            "estimated_dimensions": f"{w_px * 0.1:.1f}m × {h_px * 0.1:.1f}m",
                            "shadow_length_px": int(h_px * 0.8),
                            "shadow_direction": "SW",
                            "_inference_meta": {
                                "mode": "YOLOv8_AI",
                                "version": f"YOLOv8 ({tag})",
                            },
                        })
                        det_idx += 1
                except Exception as exc:
                    print(f"[MANTHAN] Model '{tag}' inference error: {exc}")

        # ---------- ONNX pass (YOLO12) ----------
        if self.onnx_models:
            for tag, session, class_names in self.onnx_models:
                try:
                    input_name = session.get_inputs()[0].name
                    
                    # YOLO12 ONNX expects 640x640 RGB normalized
                    img_h, img_w = image.shape[:2]
                    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # safe: image is BGR8
                    resized = cv2.resize(rgb, (640, 640))
                    image_np = np.asarray(resized, dtype=np.float32) / 255.0
                    image_np = np.transpose(image_np, (2, 0, 1))[None, ...]
                    
                    raw_outputs = session.run(None, {input_name: image_np})[0]
                    # Output is (1, 5, 8400) -> reshape to (8400, 5)
                    predictions = np.squeeze(raw_outputs).T
                    
                    # Filter by confidence
                    conf_thresh = 0.20
                    valid_preds = predictions[predictions[:, 4] > conf_thresh]
                    
                    for p in valid_preds:
                        cx_norm, cy_norm, w_norm, h_norm = p[:4]
                        conf = float(p[4])
                        cls_idx = 0
                        cls_name = class_names[cls_idx]
                        
                        # Scale back to original image size
                        # Note: if the model predicts absolute coords based on 640x640:
                        x_center = cx_norm * (img_w / 640.0)
                        y_center = cy_norm * (img_h / 640.0)
                        w_px = w_norm * (img_w / 640.0)
                        h_px = h_norm * (img_h / 640.0)
                        
                        x1 = x_center - w_px / 2.0
                        y1 = y_center - h_px / 2.0
                        x2 = x_center + w_px / 2.0
                        y2 = y_center + h_px / 2.0
                        
                        box_area = w_px * h_px
                        img_area = img_h * img_w
                        if box_area > img_area * 0.85 or box_area < img_area * 0.001:
                            continue
                            
                        # --- Dark Area / Shadow Guard ---
                        x1_int, y1_int, x2_int, y2_int = int(x1), int(y1), int(x2), int(y2)
                        x1_int, y1_int = max(0, x1_int), max(0, y1_int)
                        x2_int, y2_int = min(img_w, x2_int), min(img_h, y2_int)
                        if x2_int > x1_int and y2_int > y1_int:
                            crop = gray_check[y1_int:y2_int, x1_int:x2_int]
                            if np.mean(crop) < 30:  # Box is almost purely black/dark grey
                                continue
                            
                        detections.append({
                            "detection_id": f"ONNX-{image_identity[:4]}-{det_idx}",
                            "class_name": cls_name,
                            "confidence": round(conf, 4),
                            "anomaly_score": int(conf * 100),
                            "priority": "CRITICAL" if conf > 0.6 else ("HIGH" if conf > 0.4 else "MEDIUM"),
                            "bbox": [int(x1), int(y1), int(x2), int(y2)],
                            "estimated_dimensions": f"{w_px * 0.1:.1f}m × {h_px * 0.1:.1f}m",
                            "shadow_length_px": int(h_px * 0.8),
                            "shadow_direction": "SW",
                            "_inference_meta": {
                                "mode": "ONNX_AI",
                                "version": f"YOLO12 ({tag})",
                            },
                        })
                        det_idx += 1
                        
                except Exception as exc:
                    print(f"[MANTHAN] ONNX Model '{tag}' inference error: {exc}")

        if detections:
            # Deduplicate overlapping boxes from different models
            detections = _cross_model_nms(detections, iou_thresh=0.40)
            return detections

        # ---------- Enhanced OpenCV heuristic fallback ----------
        return self._heuristic_detect(image, image_identity)

    # ------------------------------------------------------------------ #
    #  Enhanced heuristic detector (OpenCV)                                #
    # ------------------------------------------------------------------ #
    def _heuristic_detect(self, image: np.ndarray, image_identity: str) -> list[dict[str, Any]]:
        gray = cv2.cvtColor(_to_bgr8(image), cv2.COLOR_BGR2GRAY)
        h_img, w_img = gray.shape[:2]
        img_area = h_img * w_img

        # --- Multi-scale preprocessing for better anomaly isolation ---
        # 1. CLAHE to enhance local contrast in sonar imagery
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # 2. Adaptive threshold — captures anomalies across varying backgrounds
        thresh = cv2.adaptiveThreshold(
            cv2.medianBlur(enhanced, 7),
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=31,
            C=-8,
        )

        # 3. Morphological operations to group nearby blobs
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        morphed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close, iterations=2)
        morphed = cv2.morphologyEx(morphed, cv2.MORPH_OPEN, kernel_open, iterations=1)

        contours, _ = cv2.findContours(morphed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # --- Filter: ignore too-small noise and too-large border junk ---
        min_area = max(500, img_area * 0.005)     # at least 0.5% of image
        max_area = img_area * 0.50                 # no more than 50%
        good = [c for c in contours if min_area < cv2.contourArea(c) < max_area]
        good.sort(key=cv2.contourArea, reverse=True)

        detections: list[dict[str, Any]] = []
        for idx, contour in enumerate(good[:3]):     # top-3 anomalies only
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)

            # Pad bounding box slightly for better visual fit
            pad_x = int(w * 0.08)
            pad_y = int(h * 0.08)
            x = max(0, x - pad_x)
            y = max(0, y - pad_y)
            w = min(w_img - x, w + 2 * pad_x)
            h = min(h_img - y, h + 2 * pad_y)

            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull) or 1
            solidity = area / hull_area
            aspect = max(w, h) / max(min(w, h), 1)

            # Classification heuristics
            if aspect > 5.0:
                cls_name, priority = "SUBSEA CABLE / PIPE", "HIGH"
            elif area > (img_area * 0.08) and solidity > 0.85:
                cls_name, priority = "SHIPWRECK", "CRITICAL"
            elif area > (img_area * 0.03):
                cls_name, priority = "SHIPWRECK", "CRITICAL"
            elif solidity > 0.90 and aspect < 1.6 and area < (img_area * 0.02):
                cls_name, priority = "CRAB POT / DEBRIS", "MEDIUM"
            else:
                cls_name, priority = "MARINE DEBRIS", "MEDIUM"

            conf = min(0.92, 0.55 + (area / img_area) * 3)
            detections.append({
                "detection_id": f"DEMO-{image_identity[:4]}-{idx}",
                "class_name": cls_name,
                "confidence": round(conf, 4),
                "anomaly_score": min(100, int(55 + solidity * 35)),
                "priority": priority,
                "bbox": [x, y, x + w, y + h],
                "estimated_dimensions": f"{w * 0.1:.1f}m × {h * 0.1:.1f}m",
                "shadow_length_px": int(h * 0.8),
                "shadow_direction": "SW",
                "_inference_meta": {
                    "mode": "DEMO_ENHANCED",
                    "version": self.model_name,
                },
            })

        # If heuristic also found nothing meaningful → report clean scan
        if not detections:
            detections.append({
                "detection_id": f"SCAN-{image_identity[:6]}",
                "class_name": "NO ANOMALY DETECTED",
                "confidence": 0.0,
                "anomaly_score": 0,
                "priority": "NONE",
                "bbox": [0, 0, 0, 0],
                "estimated_dimensions": "N/A",
                "shadow_length_px": 0,
                "shadow_direction": "None",
                "_inference_meta": {
                    "mode": "CLEAN_SCAN",
                    "version": self.model_name,
                },
            })

        return detections
