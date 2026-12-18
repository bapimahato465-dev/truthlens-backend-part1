"""Lightweight face detection (OpenCV Haar cascade, no extra downloads).
Reused by the video module later."""
import cv2
import numpy as np

_cascade = None


def _get_cascade():
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return _cascade


def detect_largest_face(rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return (x, y, w, h) of the largest face in an RGB array, or None."""
    h, w = rgb.shape[:2]
    scale = min(1.0, 800.0 / max(h, w))
    small = cv2.resize(rgb, (int(w * scale), int(h * scale))) if scale < 1.0 else rgb
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    min_size = max(40, int(min(gray.shape[:2]) * 0.08))
    faces = _get_cascade().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(min_size, min_size))
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    return int(x / scale), int(y / scale), int(fw / scale), int(fh / scale)


def crop_with_margin(rgb: np.ndarray, box: tuple[int, int, int, int], margin: float = 0.3):
    """Crop a face box with extra context. Returns (crop, (x, y, w, h) of the crop)."""
    x, y, w, h = box
    mx, my = int(w * margin), int(h * margin)
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(rgb.shape[1], x + w + mx), min(rgb.shape[0], y + h + my)
    return rgb[y0:y1, x0:x1], (x0, y0, x1 - x0, y1 - y0)
