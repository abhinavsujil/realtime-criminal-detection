import json
import os
import threading
import time
import urllib.request
import cv2


class AlertManager:
    """Debounced event-driven alert dispatcher for watchlist hits."""

    def __init__(self, log_dir="alerts_log", cooldown_sec=10, webhook_url=None):
        self.log_dir = log_dir
        self.captures_dir = os.path.join(log_dir, "captures")
        self.events_file = os.path.join(log_dir, "events.jsonl")
        self.cooldown_sec = cooldown_sec
        self.webhook_url = webhook_url or os.environ.get("ALERT_WEBHOOK_URL")
        self._last_alert = {}
        self._lock = threading.Lock()

        os.makedirs(self.captures_dir, exist_ok=True)

    def trigger(self, subject, score, frame):
        now = time.time()
        with self._lock:
            prev = self._last_alert.get(subject, 0.0)
            if now - prev < self.cooldown_sec:
                return False
            self._last_alert[subject] = now

        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
        safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in subject)
        snap_path = os.path.join(self.captures_dir, f"{ts}_{safe_name}.jpg")
        cv2.imwrite(snap_path, frame)

        event = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now)),
            "subject": subject,
            "confidence": score,
            "snapshot": snap_path,
        }
        with open(self.events_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

        print(f"[ALERT] Match: {subject} (score={score}) -> {snap_path}")

        if self.webhook_url:
            threading.Thread(
                target=self._post_webhook, args=(event,), daemon=True
            ).start()
        return True

    def _post_webhook(self, payload):
        req = urllib.request.Request(
            self.webhook_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=3):
                pass
        except Exception as exc:
            print(f"[WARN] Webhook delivery failed: {exc}")
