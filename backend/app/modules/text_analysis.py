"""Orchestrates text/claim misinformation analysis using heuristic linguistic signals."""
import re
import time

from ..scoring import clamp01, verdict_from_score

CLICKBAIT_PHRASES = [
    "shocking", "you won't believe", "secret they don't want", "miracle cure",
    "doctors hate", "100% real", "100% fake", "breaking news", "must watch",
    "forward to everyone", "share before deleted", "share immediately",
    "forwarded as received", "govt giving free", "free recharge", "claim now",
]

URGENCY_PHRASES = [
    "urgent", "immediately", "right now", "before it's deleted", "last chance",
    "act fast", "limited time", "alert", "warning", "viral",
]

UNVERIFIED_SOURCE_PHRASES = [
    "sources say", "some people say", "heard that", "whatsapp university",
    "according to a message", "my friend told me", "secret report",
]


def _find_matches(text_lower: str, phrases: list[str]) -> list[str]:
    return [p for p in phrases if p in text_lower]


def analyze_text(text: str) -> dict:
    t0 = time.perf_counter()
    cleaned = (text or "").strip()
    if len(cleaned) < 5:
        raise ValueError("Please provide at least 5 characters of text to analyze.")

    text_lower = cleaned.lower()
    words = re.findall(r"\b\w+\b", cleaned)
    word_count = len(words)

    clickbait_hits = _find_matches(text_lower, CLICKBAIT_PHRASES)
    urgency_hits = _find_matches(text_lower, URGENCY_PHRASES)
    source_hits = _find_matches(text_lower, UNVERIFIED_SOURCE_PHRASES)

    # Check ALL-CAPS shouting ratio (ignore short words)
    alpha_words = [w for w in words if len(w) >= 3 and w.isalpha()]
    caps_words = [w for w in alpha_words if w.isupper()]
    caps_ratio = (len(caps_words) / len(alpha_words)) if alpha_words else 0.0

    # Check excessive punctuation (e.g. "!!!", "???")
    exclamations = cleaned.count("!")
    questions = cleaned.count("?")
    excessive_punct = exclamations >= 3 or "!!" in cleaned or "??" in cleaned

    # Check suspicious link patterns
    urls = re.findall(r"https?://\S+", cleaned)

    # Weighted risk score (0 = looks neutral/real, 1 = looks like misinformation)
    score = 0.08  # low baseline
    reasons = []

    if clickbait_hits:
        pts = min(0.35, 0.14 * len(clickbait_hits))
        score += pts
        reasons.append(f"Contains clickbait or viral-forward phrases: {', '.join(clickbait_hits[:4])}.")

    if urgency_hits:
        pts = min(0.22, 0.09 * len(urgency_hits))
        score += pts
        reasons.append(f"Uses urgency/alarmist language: {', '.join(urgency_hits[:4])}.")

    if source_hits:
        pts = min(0.20, 0.12 * len(source_hits))
        score += pts
        reasons.append(f"Cites vague or unverified sources: {', '.join(source_hits[:3])}.")

    if caps_ratio >= 0.25:
        score += 0.15
        reasons.append(f"High use of ALL-CAPS words ({caps_ratio:.0%}), common in sensational claims.")

    if excessive_punct:
        score += 0.10
        reasons.append("Excessive exclamation/question marks detected.")

    if len(urls) >= 2:
        score += 0.08
        reasons.append(f"Contains multiple links ({len(urls)}); verify the domains before sharing.")

    if not reasons:
        reasons.append("No strong clickbait, urgency, or unverified-forward patterns detected.")
        reasons.append("Note: This check analyzes writing style and patterns; always cross-check factual claims with reliable news sources.")

    combined = clamp01(score)
    verdict, confidence = verdict_from_score(combined)

    return {
        "kind": "text",
        "verdict": verdict,
        "confidence": confidence,
        "combined_score": round(combined, 4),
        "fake_probability": round(combined, 4),
        "real_probability": round(1 - combined, 4),
        "word_count": word_count,
        "char_count": len(cleaned),
        "signals": {
            "clickbait_hits": clickbait_hits,
            "urgency_hits": urgency_hits,
            "unverified_source_hits": source_hits,
            "caps_ratio": round(caps_ratio, 4),
            "exclamations": exclamations,
            "questions": questions,
            "url_count": len(urls),
        },
        "reasons": reasons,
        "model_id": "heuristic-text-v1",
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }