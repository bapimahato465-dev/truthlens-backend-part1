
"""Improved image/PDF provenance and metadata scanner."""

import hashlib
import re
import time
import logging

from ..scoring import clamp01, verdict_from_score

log = logging.getLogger("truthlens.provenance")


C2PA_MARKERS = [
    b"c2pa",
    b"jumb",
    b"c2ma",
    b"c2as",
]

XMP_MARKERS = [
    b"http://ns.adobe.com/xap/1.0/",
    b"<x:xmpmeta",
    b"xmpMM:",
]

AI_TOOL_KEYWORDS = [
    "midjourney",
    "dall-e",
    "dalle",
    "stable diffusion",
    "stablediffusion",
    "comfyui",
    "automatic1111",
    "firefly",
    "imagen",
    "leonardo.ai",
    "runway",
    "synthid",
    "ai generated",
    "ai-generated",
]

EDITING_TOOL_KEYWORDS = [
    "photoshop",
    "canva",
    "gimp",
    "lightroom",
    "snapseed",
    "picsart",
    "ilovepdf",
    "sejda",
    "smallpdf",
    "inkscape",
    "affinity photo",
]


def detect_file_type(data: bytes) -> str:
    """Identify common file formats using file signatures."""

    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"

    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return "gif"

    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "webp"

    if data.startswith(b"%PDF"):
        return "pdf"

    if data.startswith(b"BM"):
        return "bmp"

    if data.startswith(b"II*\x00") or data.startswith(b"MM\x00*"):
        return "tiff"

    return "unknown"


def analyze_provenance(
    file_bytes: bytes,
    filename: str = "file"
) -> dict:

    t0 = time.perf_counter()

    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    # Calculate SHA-256 fingerprint
    sha256_hash = hashlib.sha256(file_bytes).hexdigest()

    file_size = len(file_bytes)

    # Detect file type
    file_type = detect_file_type(file_bytes)

    # Scan the complete file for binary provenance markers.
    sample_lower = file_bytes.lower()

    c2pa_hits = [
        marker.decode("ascii")
        for marker in C2PA_MARKERS
        if marker in sample_lower
    ]

    has_xmp = any(
        marker.lower() in sample_lower
        for marker in XMP_MARKERS
    )

    # Decode a bounded portion for readable metadata signatures.
    text_sample = (
        sample_lower[:2 * 1024 * 1024]
        + sample_lower[-512 * 1024:]
    )

    decoded_text = text_sample.decode(
        "latin-1",
        errors="ignore"
    )

    # Detect AI generation software
    ai_hits = [
        keyword
        for keyword in AI_TOOL_KEYWORDS
        if keyword in decoded_text
    ]

    # Detect editing software
    edit_hits = [
        keyword
        for keyword in EDITING_TOOL_KEYWORDS
        if keyword in decoded_text
    ]

    # Extract software metadata hints
    software_matches = re.findall(
        r'(?:software|creator|producer|tool)'
        r'["\'>:\s=]{1,6}'
        r'([a-z0-9._\-\s]{3,35})',
        decoded_text,
        flags=re.IGNORECASE
    )

    software_hints = sorted({
        match.strip()
        for match in software_matches
        if len(match.strip()) >= 3
    })[:5]

    # Conservative suspicious-signal scoring.
    # This is NOT a calibrated probability of forgery.
    score = 0.10

    flags = []
    reasons = []

    # C2PA / JUMBF detection
    if c2pa_hits:
        flags.append("c2pa_present")

        reasons.append(
            "C2PA/JUMBF-like content credential markers were detected. "
            "Cryptographic signature verification is still required."
        )
    else:
        flags.append("no_c2pa")

        reasons.append(
            "No C2PA/JUMBF markers were detected. "
            "This does not prove that the file is fake."
        )

    # XMP metadata detection
    if has_xmp:
        flags.append("xmp_present")

        reasons.append(
            "XMP metadata was detected inside the file."
        )
    else:
        flags.append("no_xmp")

    # AI software detection
    if ai_hits:
        score += 0.35

        flags.append("ai_tool_marker")

        reasons.append(
            "Possible AI generation software signatures detected: "
            + ", ".join(ai_hits[:5])
        )

    # Editing software detection
    if edit_hits:
        score += 0.10

        flags.append("editing_tool_marker")

        reasons.append(
            "Possible editing software signatures detected: "
            + ", ".join(edit_hits[:5])
        )

    # Unknown file format
    if file_type == "unknown":
        flags.append("unknown_file_format")

        reasons.append(
            "File format could not be identified using its signature."
        )

    # Final score
    combined = clamp01(score)

    verdict, confidence = verdict_from_score(combined)

    elapsed_ms = int(
        (time.perf_counter() - t0) * 1000
    )

    return {
        "kind": "provenance",

        "filename": filename,
        "file_type": file_type,

        "verdict": verdict,
        "confidence": confidence,

        "combined_score": round(combined, 4),

        "fake_probability": round(combined, 4),
        "real_probability": round(1.0 - combined, 4),

        "sha256": sha256_hash,
        "file_size_bytes": file_size,

        "provenance": {
            "c2pa_markers_found": bool(c2pa_hits),
            "c2pa_markers": c2pa_hits,

            "xmp_metadata_found": has_xmp,

            "ai_tool_hits": ai_hits,
            "editing_tool_hits": edit_hits,

            "software_hints": software_hints,
        },

        "flags": flags,
        "reasons": reasons,

        "model_id": "provenance-scanner-v2",

        "elapsed_ms": elapsed_ms,
    }
