"""Orchestrates video deepfake analysis by sampling frames and reusing the image detector."""
import math
import os
import tempfile
import time
from typing import Tuple

import cv2
import numpy as np
from PIL import Image

from ..scoring import clamp01
from .faces import crop_with_margin, detect_largest_face
from .forensics import to_data_url
from .image_detector import get_image_detector

MAX_FRAMES = 16
TOP_FRACTION = 0.30      # sabse suspicious frames ka hissa jo verdict decide karta hai
NO_FACE_DAMPEN = 0.6     # face na mile to score 0.5 ki taraf kheencha jata hai
MAX_FRAME_SIDE = 1280    # bade frames ko shrink karte hain (speed + memory)


def _sample_indices(total: int, count: int) -> list:
    """Har segment ke beech ka frame (pehla/aakhri kaala frame avoid hota hai)."""
    count = max(1, min(count, total))
    edges = np.linspace(0, total, num=count + 1)
    centres = ((edges[:-1] + edges[1:]) / 2).astype(int)
    return np.clip(centres, 0, total - 1).tolist()


def _shrink(bgr: np.ndarray, max_side: int = MAX_FRAME_SIDE) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        return cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return bgr


def _open_capture(path: str):
    cap = cv2.VideoCapture(path)
    if cap.isOpened():
        # Phone videos ka rotation metadata apply karo (agar OpenCV version support kare)
        auto = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
        if auto is not None:
            try:
                cap.set(auto, 1)
            except Exception:
                pass
    return cap


def _read_by_seek(cap, total: int, count: int) -> list:
    frames = []
    for idx in _sample_indices(total, count):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if ok and bgr is not None:
            frames.append((int(idx), _shrink(bgr)))
    return frames


def _read_sequential(path: str, count: int) -> Tuple[list, int]:
    """Seek kaam na kare (ya frame count 0 ho) to poori video ek baar padhkar frames nikalta hai."""
    cap = _open_capture(path)
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    if n == 0:
        return [], 0

    targets = set(_sample_indices(n, count))
    last = max(targets)
    cap = _open_capture(path)
    frames = []
    i = 0
    while cap.grab():
        if i in targets:
            ok, bgr = cap.retrieve()
            if ok and bgr is not None:
                frames.append((i, _shrink(bgr)))
        i += 1
        if i > last:
            break
    cap.release()
    return frames, n


def _dampen(x: float) -> float:
    return 0.5 + (x - 0.5) * NO_FACE_DAMPEN


def _verdict(strong: float, combined: float) -> Tuple[str, float]:
    if strong >= 0.85 or combined >= 0.70:
        return "Fake", round(max(strong, combined), 4)
    if strong >= 0.50 or combined >= 0.40:
        return "Suspicious", round(max(strong, combined), 4)
    return "Real", round(1.0 - max(strong, combined), 4)


def analyze_video(video_bytes: bytes, suffix: str = ".mp4", max_frames: int = MAX_FRAMES) -> dict:
    t0 = time.perf_counter()
    detector = get_image_detector()

    tmp_path = None
    cap = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        cap = _open_capture(tmp_path)
        if not cap.isOpened():
            raise ValueError("Could not open video file.")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0 or fps > 1000:
            fps = 0.0

        # 1. Frames padho: pehle seek, fail ho to sequential fallback
        frames = []
        if total_frames > 0:
            frames = _read_by_seek(cap, total_frames, max_frames)
        expected = min(max_frames, total_frames) if total_frames > 0 else max_frames
        cap.release()
        cap = None

        if len(frames) < max(1, expected // 2):
            frames, counted = _read_sequential(tmp_path, max_frames)
            if total_frames <= 0:
                total_frames = counted

        if not frames:
            raise ValueError("No readable frames found in video.")

        duration_sec = round(total_frames / fps, 2) if fps > 0 and total_frames > 0 else 0.0

        # 2. Har frame par detector
        frame_scores = []
        faces_found = 0
        best_heatmap = None
        best_fake_p = -1.0

        for idx, bgr in frames:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            box = detect_largest_face(rgb)
            if box is not None:
                crop, _ = crop_with_margin(rgb, box)
                target = Image.fromarray(crop)
                faces_found += 1
            else:
                target = Image.fromarray(rgb)

            pred = detector.predict(target)
            model_p = float(pred["fake_probability"])
            frame_scores.append({
                "frame_index": int(idx),
                "timestamp_sec": round(idx / fps, 2) if fps > 0 else None,
                "fake_probability": round(model_p, 4),
                "face_detected": box is not None,
            })

            if model_p > best_fake_p and pred.get("heatmap_rgb") is not None:
                best_fake_p = model_p
                best_heatmap = to_data_url(Image.fromarray(pred["heatmap_rgb"]), fmt="JPEG", max_side=512)

        # 3. Aggregation: top-k suspicious frames + overall average
        probs = sorted((f["fake_probability"] for f in frame_scores), reverse=True)
        avg_p = float(np.mean(probs))
        max_p = float(probs[0])
        k = max(1, math.ceil(len(probs) * TOP_FRACTION))
        top_mean = float(np.mean(probs[:k]))
        flagged = sum(1 for p in probs if p >= 0.5)

        strong = top_mean
        combined = 0.70 * top_mean + 0.30 * avg_p

        if faces_found == 0:
            strong = _dampen(strong)
            combined = _dampen(combined)

        strong = clamp01(strong)
        combined = clamp01(combined)
        verdict, confidence = _verdict(strong, combined)

        # 4. Reasons
        reasons = [
            f"Sampled {len(frame_scores)} frames across the video.",
            f"Average fake probability is {avg_p:.0%}; the most suspicious frames average {top_mean:.0%} (peak {max_p:.0%}).",
            f"{flagged} of {len(frame_scores)} frames scored 50% or higher for fake.",
        ]
        if faces_found == 0:
            reasons.append("No face detected in sampled frames, so the result is less reliable.")
        else:
            reasons.append(f"Face detected in {faces_found}/{len(frame_scores)} sampled frames.")

        suspicious_frames = [
            f for f in sorted(frame_scores, key=lambda r: r["fake_probability"], reverse=True)[:3]
            if f["fake_probability"] >= 0.5
        ]
        if suspicious_frames and flagged < len(frame_scores):
            reasons.append("Only part of the video looks manipulated; see the most suspicious frames.")

        return {
            "kind": "video",
            "verdict": verdict,
            "confidence": confidence,
            "combined_score": round(combined, 4),
            "fake_probability": round(strong, 4),
            "real_probability": round(1.0 - strong, 4),
            "average_fake_probability": round(avg_p, 4),
            "max_frame_fake_probability": round(max_p, 4),
            "flagged_frames": flagged,
            "frames_analyzed": len(frame_scores),
            "faces_detected_frames": faces_found,
            "duration_sec": duration_sec,
            "fps": round(fps, 2),
            "frame_results": frame_scores,
            "suspicious_frames": suspicious_frames,
            "heatmap": best_heatmap,
            "reasons": reasons,
            "model_id": detector.model_id,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }
    finally:
        if cap is not None:
            cap.release()
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)