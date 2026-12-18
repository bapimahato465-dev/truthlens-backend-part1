import io

import numpy as np
from PIL import Image, PngImagePlugin

from app.modules.forensics import error_level_analysis, exif_report
from app.scoring import verdict_from_score


def _noise_image(size=(200, 160)):
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))


def test_ela_returns_score_and_image():
    out = error_level_analysis(_noise_image())
    assert 0.0 <= out["score"] <= 1.0
    assert out["image"].startswith("data:image/png;base64,")


def test_exif_missing_is_weak_flag():
    rep = exif_report(_noise_image())
    assert rep["present"] is False and rep["score"] == 0.35 and rep["flags"]


def test_png_generator_chunk_detected():
    buf = io.BytesIO()
    meta = PngImagePlugin.PngInfo()
    meta.add_text("parameters", "a cat, Steps: 20, Sampler: Euler a")
    _noise_image().save(buf, "PNG", pnginfo=meta)
    buf.seek(0)
    rep = exif_report(Image.open(buf))
    assert rep["score"] == 1.0 and "AI image generator" in rep["flags"][0]


def test_verdict_thresholds():
    assert verdict_from_score(0.9)[0] == "Likely Fake"
    assert verdict_from_score(0.5)[0] == "Suspicious"
    assert verdict_from_score(0.1)[0] == "Real"
