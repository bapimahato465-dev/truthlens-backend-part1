import base64
import io
import re
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import ExifTags, Image, ImageChops
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_ID = "dima806/deepfake_vs_real_image_detection"

FAKE_WORDS = {"fake", "deepfake", "ai", "artificial", "generated", "synthetic"}
REAL_WORDS = {"real", "human", "authentic", "genuine"}

_processor = None
_model = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Face cascade ek baar load hota hai (har request par nahi)
_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def _load_model():
    global _processor, _model
    if _processor is None or _model is None:
        _processor = AutoImageProcessor.from_pretrained(MODEL_ID)
        _model = AutoModelForImageClassification.from_pretrained(MODEL_ID).to(_device)
        _model.eval()
    return _processor, _model


def _limit_size(img: Image.Image, max_side: int = 1024) -> Image.Image:
    w, h = img.size
    scale = max_side / max(w, h)
    if scale < 1:
        return img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    return img


def _to_base64_jpeg(img: Image.Image, quality: int = 85) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def _to_base64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def _detect_largest_face(img: Image.Image) -> Tuple[bool, Optional[list], Optional[Image.Image]]:
    rgb = np.array(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    faces = _face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
    )

    if len(faces) == 0:
        return False, None, None

    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    pad_x = int(w * 0.2)
    pad_y = int(h * 0.2)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(rgb.shape[1], x + w + pad_x)
    y2 = min(rgb.shape[0], y + h + pad_y)

    face_crop = Image.fromarray(rgb[y1:y2, x1:x2])
    return True, [int(x), int(y), int(w), int(h)], face_crop


def _label_words(label: str) -> set:
    return set(re.split(r"[^a-z0-9]+", label.lower()))


def _predict_probs(img: Image.Image) -> Tuple[float, float]:
    processor, model = _load_model()
    inputs = processor(images=img.convert("RGB"), return_tensors="pt").to(_device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()

    id2label = model.config.id2label
    fake_prob = 0.0
    real_prob = 0.0

    for idx, prob in enumerate(probs):
        words = _label_words(str(id2label.get(idx, "")))
        if words & FAKE_WORDS:
            fake_prob = float(prob)
        elif words & REAL_WORDS:
            real_prob = float(prob)

    # Agar label match nahi hua to 2-class fallback
    if fake_prob == 0.0 and real_prob == 0.0 and len(probs) == 2:
        fake_prob = float(probs[0])
        real_prob = float(probs[1])

    # Agar sirf ek mila to dusra uska complement
    if fake_prob > 0.0 and real_prob == 0.0:
        real_prob = 1.0 - fake_prob
    elif real_prob > 0.0 and fake_prob == 0.0:
        fake_prob = 1.0 - real_prob

    return round(fake_prob, 4), round(real_prob, 4)


def _compute_heatmap(img: Image.Image) -> str:
    """Lightweight edge/high-frequency overlay heatmap (CPU par fast)."""
    small = _limit_size(img.convert("RGB"), 1024)
    rgb = np.array(small)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
    lap_norm = cv2.GaussianBlur(lap, (21, 21), 0)
    if lap_norm.max() > 0:
        lap_norm = (lap_norm / lap_norm.max() * 255).astype(np.uint8)
    else:
        lap_norm = np.zeros_like(gray, dtype=np.uint8)

    colored = cv2.applyColorMap(lap_norm, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(rgb, 0.55, colored_rgb, 0.45, 0)
    return _to_base64_jpeg(Image.fromarray(overlay))


def _compute_ela(img: Image.Image, quality: int = 90) -> dict:
    # Score original size par nikalte hain, sirf visual resize hota hai
    rgb = img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")

    diff = ImageChops.difference(rgb, resaved)
    diff_np = np.array(diff, dtype=np.float32)

    mean_err = float(np.mean(diff_np))
    std_err = float(np.std(diff_np))
    max_err = float(np.max(diff_np)) if diff_np.size else 1.0
    scale = 255.0 / max(max_err, 1.0)
    ela_vis = np.clip(diff_np * scale * 0.85, 0, 255).astype(np.uint8)

    score = min(max((std_err / 18.0) * 0.6 + (mean_err / 12.0) * 0.4, 0.0), 1.0)
    return {
        "score": round(score, 4),
        "image": _to_base64_png(_limit_size(Image.fromarray(ela_vis))),
    }


def _check_exif(img: Image.Image) -> dict:
    fields = {}
    flags = []
    score = 0.0

    try:
        raw_exif = img.getexif()
    except Exception:
        raw_exif = None

    if not raw_exif:
        flags.append(
            "No camera metadata (common after social-media re-uploads, "
            "but also typical of generated images)."
        )
        return {"present": False, "fields": {}, "flags": flags, "score": 0.35}

    wanted = {"Make", "Model", "Software", "DateTime", "DateTimeOriginal"}

    for tag_id, value in raw_exif.items():
        tag = ExifTags.TAGS.get(tag_id, str(tag_id))
        if tag in wanted:
            fields[tag] = str(value)[:100]

    # DateTimeOriginal Exif sub-IFD me hota hai
    try:
        exif_ifd = raw_exif.get_ifd(0x8769)
        for tag_id, value in exif_ifd.items():
            tag = ExifTags.TAGS.get(tag_id, str(tag_id))
            if tag in wanted:
                fields[tag] = str(value)[:100]
    except Exception:
        pass

    software = fields.get("Software", "").lower()
    if any(
        k in software
        for k in ["photoshop", "gimp", "canva", "midjourney", "stable diffusion", "dall-e", "firefly"]
    ):
        flags.append(f"Editing/AI software detected in EXIF: {fields['Software']}")
        score = 0.75
    elif not fields.get("Make") and not fields.get("Model"):
        flags.append("Camera Make/Model missing from EXIF metadata.")
        score = 0.30

    return {"present": True, "fields": fields, "flags": flags, "score": round(score, 4)}


def analyze_image(img: Image.Image) -> dict:
    t0 = time.time()
    rgb_img = img.convert("RGB")
    reasons = []

    # 1. Face detection
    face_detected, face_box, face_crop = _detect_largest_face(rgb_img)

    # 2. Classifier (full image + face crop)
    full_fake_prob, full_real_prob = _predict_probs(rgb_img)

    if face_detected and face_crop is not None:
        face_fake_prob, face_real_prob = _predict_probs(face_crop)
        if full_fake_prob >= face_fake_prob:
            fake_prob, real_prob = full_fake_prob, full_real_prob
            reasons.append(
                f"Full-image classifier detected a {round(full_fake_prob * 100)}% fake probability "
                f"(face crop was {round(face_fake_prob * 100)}%)."
            )
        else:
            fake_prob, real_prob = face_fake_prob, face_real_prob
            reasons.append(
                f"Face-crop classifier detected a {round(face_fake_prob * 100)}% fake probability "
                f"(full image was {round(full_fake_prob * 100)}%)."
            )
        reasons.append("Analysed both the detected face region and the full image.")
    else:
        fake_prob, real_prob = full_fake_prob, full_real_prob
        reasons.append(f"Deepfake classifier gives a {round(fake_prob * 100)}% chance this image is fake.")
        reasons.append("No clear face detected; analysed the full image.")

    # 3. ELA, EXIF, Heatmap
    ela = _compute_ela(rgb_img)
    exif = _check_exif(img)
    heatmap_b64 = _compute_heatmap(rgb_img)

    ela_score = ela["score"]
    exif_score = exif["score"]

    if ela_score >= 0.45:
        reasons.append("Error Level Analysis shows uneven compression, which can point to edited regions.")
    for f in exif["flags"]:
        reasons.append(f)

    # 4. Combined score
    combined_score = (0.65 * fake_prob) + (0.25 * ela_score) + (0.10 * exif_score)

    # Smart ELA boost: local editing / inpainting pakadne ke liye
    if ela_score >= 0.60 and fake_prob < 0.30 and combined_score < 0.45:
        combined_score = 0.48
        reasons.append(
            "High Error Level Analysis (ELA) anomaly flagged possible local editing "
            "(e.g., AI inpainting or outfit/background replacement) despite a real-looking face."
        )

    combined_score = round(min(max(combined_score, 0.0), 1.0), 4)

    # 5. Verdict: model ka strong signal weighted average me dilute nahi hota
    if fake_prob >= 0.85 or combined_score >= 0.70:
        verdict = "Fake"
        confidence = round(max(fake_prob, combined_score), 4)
    elif fake_prob >= 0.50 or combined_score >= 0.40:
        verdict = "Suspicious"
        confidence = round(max(fake_prob, combined_score), 4)
    else:
        verdict = "Real"
        confidence = round(real_prob if real_prob > 0 else 1.0 - combined_score, 4)

    elapsed_ms = int((time.time() - t0) * 1000)

    return {
        "kind": "image",
        "verdict": verdict,
        "confidence": confidence,
        "combined_score": combined_score,
        "fake_probability": fake_prob,
        "real_probability": real_prob,
        "face_detected": face_detected,
        "face_box": face_box,
        "heatmap": heatmap_b64,
        "ela": ela,
        "exif": exif,
        "reasons": reasons,
        "model_id": MODEL_ID,
        "elapsed_ms": elapsed_ms,
    }