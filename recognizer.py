import os
import cv2
import numpy as np


def compute_lbp_image(gray_roi):
    """Compute 8-neighbor Local Binary Pattern (LBP) map for a 2D grayscale image."""
    img = cv2.resize(gray_roi, (128, 128))
    img = cv2.equalizeHist(img)
    padded = np.pad(img, 1, mode="edge")
    center = padded[1:-1, 1:-1]

    neighbors = [
        padded[0:-2, 0:-2],  # top-left
        padded[0:-2, 1:-1],  # top
        padded[0:-2, 2:],    # top-right
        padded[1:-1, 2:],    # right
        padded[2:, 2:],      # bottom-right
        padded[2:, 1:-1],    # bottom
        padded[2:, 0:-2],    # bottom-left
        padded[1:-1, 0:-2],  # left
    ]

    lbp = np.zeros_like(center, dtype=np.uint8)
    for bit, nb in enumerate(neighbors):
        lbp |= ((nb >= center).astype(np.uint8) << bit)
    return lbp


def lbph_descriptor(gray_roi, grid_x=8, grid_y=8, bins=32):
    """Build spatially concatenated Local Binary Patterns Histograms (LBPH) vector."""
    lbp = compute_lbp_image(gray_roi)
    h, w = lbp.shape
    cell_h, cell_w = h // grid_y, w // grid_x

    parts = []
    for r in range(grid_y):
        for c in range(grid_x):
            cell = lbp[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
            hist, _ = np.histogram(cell.ravel(), bins=bins, range=(0, 256))
            hist = hist.astype(np.float32)
            total = hist.sum()
            if total > 0:
                hist /= total
            parts.append(hist)
    return np.concatenate(parts)


def chi_square_distance(h1, h2, eps=1e-10):
    return float(0.5 * np.sum(((h1 - h2) ** 2) / (h1 + h2 + eps)))


class WatchlistMatcher:
    """Detects faces and matches them using Local Binary Patterns Histograms (LBPH)."""

    def __init__(self, watchlist_dir="watchlist", max_distance=18.0):
        cascade_path = os.path.join(
            cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
        )
        self.detector = cv2.CascadeClassifier(cascade_path)
        if self.detector.empty():
            raise RuntimeError("Failed to load OpenCV Haar face cascade.")

        self.max_distance = max_distance
        self.templates = []  # list of (label, lbph_vector)
        self._load_watchlist(watchlist_dir)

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
                self.templates.append((subject, lbph_descriptor(roi)))

    def scan_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = self.detector.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60)
        )

        results = []
        for (x, y, w, h) in boxes:
            roi = gray[y : y + h, x : x + w]
            desc = lbph_descriptor(roi)

            best_label = "Unknown"
            best_dist = float("inf")
            for label, tmpl_desc in self.templates:
                dist = chi_square_distance(desc, tmpl_desc)
                if dist < best_dist:
                    best_dist = dist
                    best_label = label

            matched = bool(self.templates) and best_dist <= self.max_distance
            confidence = max(0.0, min(1.0, 1.0 - (best_dist / (self.max_distance * 2.0)))) if self.templates else 0.0
            results.append(
                {
                    "box": (int(x), int(y), int(w), int(h)),
                    "label": best_label if matched else "Unknown",
                    "score": round(confidence, 3),
                    "distance": round(best_dist, 2) if self.templates else None,
                    "matched": matched,
                }
            )
        return results
