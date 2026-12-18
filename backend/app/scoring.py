"""Shared verdict logic. The fusion engine (later) reuses this."""
from .config import FAKE_THRESHOLD, SUSPICIOUS_THRESHOLD


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def verdict_from_score(score: float) -> tuple[str, float]:
    """Map a 0..1 fakeness score to (verdict, confidence)."""
    score = clamp01(score)
    if score >= FAKE_THRESHOLD:
        verdict = "Likely Fake"
    elif score >= SUSPICIOUS_THRESHOLD:
        verdict = "Suspicious"
    else:
        verdict = "Real"
    confidence = max(score, 1.0 - score)
    return verdict, round(confidence, 4)
