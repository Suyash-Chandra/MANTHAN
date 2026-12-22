# API

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/analyze` | Upload a PNG / JPEG / TIFF (≤ 25 MB). Returns the detector `mode`, real `processing_time_ms` and a list of detections. |
| `GET` | `/api/detections` | All detections in the current session. |
| `GET` | `/api/detections/{id}` | One detection. |
| `POST` | `/api/detections/{id}/feedback` | Review action: `CONFIRM`, `REJECT`, `RECOVERY_QUEUE`, or `RECLASSIFY` (with `new_class`). |
| `GET` | `/api/report/json` | Download the session as `manthan-report.json`. |
| `GET` | `/api/report/csv` | Download the session as `manthan-report.csv`. |
| `GET` | `/api/model` | Detector name, mode and number of AI models loaded. |
