
"""
TruthLens - Social Media Multimodal Analyzer
Version: social-fusion-v2

Analyzes:
- Social media images
- Captions and text
- Combined multimodal signals
- Image/text disagreement
- Analysis reliability
"""

import time
import logging

from PIL import Image

from ..scoring import clamp01, verdict_from_score
from .image_analysis import analyze_image
from .text_analysis import analyze_text


log = logging.getLogger("truthlens.social")


MIN_CAPTION_LENGTH = 5
MAX_CAPTION_LENGTH = 20000


def analyze_social_post(
    img: Image.Image | None = None,
    caption: str = "",
) -> dict:

    t0 = time.perf_counter()

    # --------------------------------
    # 1. Validate input
    # --------------------------------

    cleaned_caption = (
        caption.strip()
        if isinstance(caption, str)
        else ""
    )

    if img is None and len(cleaned_caption) < MIN_CAPTION_LENGTH:
        raise ValueError(
            "Provide a post image or a caption "
            "containing at least 5 characters."
        )

    if len(cleaned_caption) > MAX_CAPTION_LENGTH:
        raise ValueError(
            "Caption is too long. Maximum 20000 characters."
        )

    if img is not None and not isinstance(img, Image.Image):
        raise ValueError(
            "Invalid image. Please provide a valid PIL image."
        )

    # --------------------------------
    # 2. Initialize results
    # --------------------------------

    image_res = None
    text_res = None

    reasons = []
    warnings = []

    modalities = []

    # --------------------------------
    # 3. Analyze image
    # --------------------------------

    if img is not None:

        try:
            img = img.convert("RGB")

            image_res = analyze_image(img)

            modalities.append("image")

            reasons.append(
                "Image analysis completed."
            )

            reasons.extend(
                image_res.get("reasons", [])
            )

        except Exception as exc:

            log.exception(
                "Social post image analysis failed."
            )

            warnings.append(
                "Image analysis could not be completed."
            )

            if text_res is None and len(cleaned_caption) < MIN_CAPTION_LENGTH:
                raise ValueError(
                    "Image analysis failed. Please try another image."
                ) from exc

    # --------------------------------
    # 4. Analyze caption
    # --------------------------------

    if len(cleaned_caption) >= MIN_CAPTION_LENGTH:

        try:

            text_res = analyze_text(
                cleaned_caption
            )

            modalities.append("text")

            reasons.append(
                "Caption analysis completed."
            )

            reasons.extend(
                text_res.get("reasons", [])
            )

        except Exception as exc:

            log.exception(
                "Social post text analysis failed."
            )

            warnings.append(
                "Caption analysis could not be completed."
            )

            if image_res is None:
                raise ValueError(
                    "Caption analysis failed."
                ) from exc

    # --------------------------------
    # 5. Ensure at least one result
    # --------------------------------

    if image_res is None and text_res is None:

        raise ValueError(
            "No successful analysis could be completed."
        )

    # --------------------------------
    # 6. Multimodal fusion
    # --------------------------------

    image_score = (
        float(image_res["combined_score"])
        if image_res is not None
        else None
    )

    text_score = (
        float(text_res["combined_score"])
        if text_res is not None
        else None
    )

    disagreement = None

    if image_score is not None and text_score is not None:

        # Equal weighting avoids claiming one modality
        # is inherently more reliable than the other.
        combined = (
            0.50 * image_score
            + 0.50 * text_score
        )

        disagreement = abs(
            image_score - text_score
        )

        if disagreement >= 0.35:

            warnings.append(
                "Image and caption produced substantially different "
                "risk scores. Review both results separately."
            )

            reasons.append(
                "Image and caption analysis disagree."
            )

    elif image_score is not None:

        combined = image_score

    else:

        combined = text_score

    combined = clamp01(combined)

    verdict, confidence = verdict_from_score(
        combined
    )

    # --------------------------------
    # 7. Reliability information
    # --------------------------------

    if len(modalities) == 2:

        analysis_mode = "multimodal"

    elif "image" in modalities:

        analysis_mode = "image_only"

    else:

        analysis_mode = "text_only"

    if warnings:

        reliability = "limited"

    elif len(modalities) == 2:

        reliability = "standard"

    else:

        reliability = "single_modality"

    # --------------------------------
    # 8. Final response
    # --------------------------------

    return {

        "kind": "social_post",

        "verdict": verdict,

        "confidence": round(
            float(confidence),
            4,
        ),

        "combined_score": round(
            combined,
            4,
        ),

        # Compatibility fields.
        # These are heuristic risk scores,
        # not calibrated probabilities.
        "fake_probability": round(
            combined,
            4,
        ),

        "real_probability": round(
            1.0 - combined,
            4,
        ),

        "score_type": "heuristic_risk_score",

        "analysis_mode": analysis_mode,

        "reliability": reliability,

        "modalities_analyzed": modalities,

        "image_score": (
            round(image_score, 4)
            if image_score is not None
            else None
        ),

        "text_score": (
            round(text_score, 4)
            if text_score is not None
            else None
        ),

        "modality_disagreement": (
            round(disagreement, 4)
            if disagreement is not None
            else None
        ),

        "image_analysis": image_res,

        "text_analysis": text_res,

        "warnings": warnings,

        "reasons": reasons,

        "model_id": "multimodal-social-fusion-v2",

        "elapsed_ms": int(
            (time.perf_counter() - t0) * 1000
        ),

        "disclaimer": (
            "This analysis uses heuristic and model-based signals. "
            "It cannot independently establish whether a social "
            "media post is authentic or misinformation."
        ),
    }
