import os
import cv2
import numpy as np


class WatchlistMatcher:
    """Detects faces and compares cropped grayscale regions against watchlist subjects."""

    def __init__(self, watchlist_dir="watchlist", score_threshold=0.72):
        cascade_path = os.path.join(
            cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
        )
        self.detector = cv2.CascadeClassifier(cascade_path)
        if self.detector.empty():
            raise RuntimeError("Failed to load OpenCV Haar face cascade.")

        self.score_threshold = score_threshold
        self.templates = []  # list of (label, normalized_hist)
        self._load_watchlist(watchlist_dir)

    def _face_signature(self, gray_roi):
        resized = cv2.resize(gray_roi, (128, 128))
        equalized = cv2.equalizeHist(resized)
        hist = cv2.calcHist([equalized], [0], None, [64], [0, 256])
        cv2.normalize(hist, hist)
        return hist

    def _load_watchlist(self, watchlist_dir):
        if not os.path.isdir(watchlist_dir):
            return

        for subject in sorted(os.listdir(watchlist_dir)):
            subj_path = os.path.join(watchlist_dir, subject)
            if not os.path.isdir(subj_path):
                continue

            for fname in os.listdir(subj_path):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                img = cv2.imread(os.path.join(subj_path, fname), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue

                faces = self.detector.detectMultiScale(
                    img, scaleFactor=1.15, minNeighbors=5, minSize=(48, 48)
                )
                if len(faces) > 0:
                    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                    roi = img[y : y + h, x : x + w]
                else:
                    roi = img
                self.templates.append((subject, self._face_signature(roi)))

    def scan_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = self.detector.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60)
        )

        results = []
        for (x, y, w, h) in boxes:
            roi = gray[y : y + h, x : x + w]
            sig = self._face_signature(roi)

            best_label = "Unknown"
            best_score = 0.0
            for label, tmpl_sig in self.templates:
                score = float(cv2.compareHist(sig, tmpl_sig, cv2.HISTCMP_CORREL))
                if score > best_score:
                    best_score = score
                    best_label = label

            matched = best_score >= self.score_threshold
            results.append(
                {
                    "box": (int(x), int(y), int(w), int(h)),
                    "label": best_label if matched else "Unknown",
                    "score": round(best_score, 3),
                    "matched": matched,
                }
            )
        return results
