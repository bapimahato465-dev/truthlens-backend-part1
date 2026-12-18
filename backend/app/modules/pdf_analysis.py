
"""Improved PDF misinformation and document integrity analyzer."""

import io
import time
import logging

from pypdf import PdfReader

from ..scoring import clamp01, verdict_from_score
from .text_analysis import analyze_text

log = logging.getLogger("truthlens.pdf")

MAX_PAGES = 30
MAX_TEXT_CHARS = 30000

SUSPICIOUS_PRODUCERS = [
    "photoshop",
    "canva",
    "ilovepdf",
    "sejda",
    "smallpdf",
    "pdfescape",
    "foxit phantom",
    "nitro",
    "gimp",
    "inkscape",
]


def analyze_pdf(pdf_bytes: bytes) -> dict:
    t0 = time.perf_counter()

    if not pdf_bytes:
        raise ValueError("PDF file is empty.")

    if len(pdf_bytes) > 25 * 1024 * 1024:
        raise ValueError("PDF file is too large. Maximum size is 25 MB.")

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes), strict=False)
    except Exception:
        raise ValueError("Invalid or corrupted PDF file.")

    if reader.is_encrypted:
        raise ValueError("Password-protected PDFs are not supported.")

    num_pages = len(reader.pages)

    if num_pages == 0:
        raise ValueError("PDF has no readable pages.")

    # Extract document text
    pages_to_read = min(num_pages, MAX_PAGES)

    extracted_parts = []
    extraction_errors = 0

    for i in range(pages_to_read):
        try:
            page_text = reader.pages[i].extract_text() or ""

            if page_text.strip():
                extracted_parts.append(page_text)

        except Exception:
            extraction_errors += 1
            log.warning("Could not extract PDF page %s", i + 1)

    full_text = "\n".join(extracted_parts)
    full_text = full_text[:MAX_TEXT_CHARS]

    # Read metadata
    meta = reader.metadata or {}

    author = str(meta.get("/Author") or "")
    creator = str(meta.get("/Creator") or "")
    producer = str(meta.get("/Producer") or "")

    creation_date = str(meta.get("/CreationDate") or "")
    mod_date = str(meta.get("/ModDate") or "")

    metadata_flags = []
    metadata_score = 0.0

    # Metadata checks are weak indicators, not proof of forgery.
    combined_tools = f"{creator} {producer}".lower()

    matched_tools = [
        tool for tool in SUSPICIOUS_PRODUCERS
        if tool in combined_tools
    ]

    if matched_tools:
        metadata_score += 0.08
        metadata_flags.append(
            "Document metadata mentions editing software: "
            + ", ".join(matched_tools)
        )

    if creation_date and mod_date and creation_date != mod_date:
        metadata_score += 0.08
        metadata_flags.append(
            "Document modification date differs from creation date."
        )

    if not author and not creator and not producer:
        metadata_flags.append(
            "Some document metadata is missing."
        )

    metadata_score = clamp01(metadata_score)

    # Analyze extracted text
    text_result = None
    text_score = 0.10
    reasons = []

    if len(full_text.strip()) >= 10:
        try:
            text_result = analyze_text(full_text)

            text_score = float(
                text_result.get("combined_score", 0.10)
            )

            text_score = clamp01(text_score)

            reasons.extend(
                text_result.get("reasons", [])
            )

        except Exception as exc:
            log.exception("PDF text analysis failed")
            reasons.append(
                "Text analysis could not be completed."
            )

    else:
        reasons.append(
            "No selectable text found. This may be a scanned PDF. "
            "OCR is required for complete text analysis."
        )

    # Combine text and metadata scores.
    # Metadata alone must not determine whether a document is fake.
    if len(full_text.strip()) >= 10:
        combined = (
            0.85 * text_score
            + 0.15 * metadata_score
        )
    else:
        combined = (
            0.10 + 0.10 * metadata_score
        )

    combined = clamp01(combined)

    reasons.extend(metadata_flags)

    if extraction_errors:
        reasons.append(
            f"Could not read {extraction_errors} PDF page(s)."
        )

    if num_pages > MAX_PAGES:
        reasons.append(
            f"Only the first {MAX_PAGES} pages were analyzed."
        )

    if not reasons:
        reasons.append(
            "No strong suspicious document signals were detected."
        )

    verdict, confidence = verdict_from_score(combined)

    elapsed = int(
        (time.perf_counter() - t0) * 1000
    )

    return {
        "kind": "pdf",
        "verdict": verdict,
        "confidence": confidence,

        "combined_score": round(combined, 4),

        "fake_probability": round(combined, 4),
        "real_probability": round(1.0 - combined, 4),

        "pages": num_pages,
        "pages_analyzed": pages_to_read,

        "char_count": len(full_text),
        "text_preview": full_text[:300],

        "metadata": {
            "author": author or None,
            "creator": creator or None,
            "producer": producer or None,
            "creation_date": creation_date or None,
            "mod_date": mod_date or None,
            "meta_score": round(metadata_score, 4),
            "flags": metadata_flags,
        },

        "text_signals": (
            text_result.get("signals")
            if text_result else None
        ),

        "reasons": reasons,

        "model_id": "pdf-integrity-v2",
        "elapsed_ms": elapsed,
    }
