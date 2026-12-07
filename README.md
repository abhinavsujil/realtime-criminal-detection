# Real-Time Watchlist Detection

Multithreaded OpenCV video pipeline for face detection, watchlist matching, and debounced event alerting (built around the architecture from my Nov–Dec 2023 AiROBOSOFT internship).

## Structure
- `camera.py` — Producer-thread frame grabber (`VideoStream`) that drops stale frames to avoid buffer lag.
- `recognizer.py` — Haar cascade face detection and **LBPH (Local Binary Patterns Histograms)** matching (`8x8` spatial grid + Chi-Square distance) against `watchlist/<subject>/` images.
- `alerts.py` — Cooldown-debounced `AlertManager` saving snapshots, appending JSONL events, and optionally dispatching `ALERT_WEBHOOK_URL` notifications.
- `app.py` — CLI entrypoint supporting webcam, RTSP/video files, and headless mode.

## Usage
```bash
pip install -r requirements.txt
mkdir -p watchlist/sample_subject
# add reference photos inside watchlist/sample_subject/
python app.py --source 0 --threshold 18.0
```
