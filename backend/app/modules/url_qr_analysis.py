
import io
import re
import time
import ipaddress
from decimal import Decimal, InvalidOperation
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

try:
    from pyzbar.pyzbar import decode as zbar_decode
    HAS_PYZBAR = True
except Exception:
    HAS_PYZBAR = False


# ---------------- CONFIGURATION ----------------

MAX_URL_LENGTH = 4096
MAX_QR_CONTENT_LENGTH = 8192
MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000

SUSPICIOUS_TLDS = {
    "xyz", "top", "tk", "ml", "ga", "cf", "gq",
    "click", "zip", "vip", "icu", "buzz", "rest",
}

SUSPICIOUS_KEYWORDS = [
    "free", "gift", "recharge", "urgent", "claim",
    "lottery", "prize", "winner", "bonus", "reward",
    "verify", "kyc", "login", "update", "bank",
    "cashback", "offer", "limited",
]

SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl",
    "rb.gy", "is.gd", "shorturl.at",
}

COMMON_UPI_HANDLES = {
    "okaxis", "okhdfcbank", "okicici", "oksbi",
    "ybl", "ibl", "axl", "paytm", "apl", "upi",
    "sbi", "hdfcbank", "icici",
}


# ---------------- COMMON HELPERS ----------------

def _make_verdict(score: float, upi: bool = False):
    score = round(max(0.0, min(score, 1.0)), 4)

    suspicious_threshold = 0.35 if upi else 0.40

    if score >= 0.70:
        verdict = "Likely Fake"
        confidence = score
    elif score >= suspicious_threshold:
        verdict = "Suspicious"
        confidence = score
    else:
        verdict = "No obvious risk detected"
        confidence = round(1.0 - score, 4)

    return verdict, confidence, score


def _keyword_hits(value: str) -> List[str]:
    value = (value or "").lower()
    hits = []

    for keyword in SUSPICIOUS_KEYWORDS:
        pattern = r"(?<![a-z0-9])" + re.escape(keyword) + r"(?![a-z0-9])"
        if re.search(pattern, value):
            hits.append(keyword)

    return hits


def _base_result(kind: str, raw: str, t0: float) -> Dict:
    return {
        "kind": kind,
        "url": raw,
        "verdict": "Unverified",
        "confidence": 0.0,
        "combined_score": 0.0,
        "flags": [],
        "reasons": [],
        "elapsed_ms": int((time.time() - t0) * 1000),
    }


# ---------------- URL ANALYSIS ----------------

def analyze_url(url: str) -> Dict:
    t0 = time.time()
    raw = (url or "").strip()

    if not raw:
        return {
            **_base_result("url", raw, t0),
            "verdict": "Invalid",
            "reasons": ["URL is empty."],
        }

    if len(raw) > MAX_URL_LENGTH:
        return {
            **_base_result("url", raw[:100], t0),
            "verdict": "Invalid",
            "reasons": ["URL exceeds the maximum allowed length."],
        }

    if raw.lower().startswith("upi://"):
        return analyze_upi(raw)

    # Reject control characters and whitespace.
    if any(ord(ch) < 32 or ch.isspace() for ch in raw):
        return {
            **_base_result("url", raw, t0),
            "verdict": "Invalid",
            "reasons": ["URL contains whitespace or control characters."],
        }

    if not re.match(r"^https?://", raw, re.IGNORECASE):
        raw = "https://" + raw

    try:
        parsed = urlparse(raw)

        scheme = parsed.scheme.lower()
        hostname = parsed.hostname

        # Accessing port also validates malformed port values.
        port = parsed.port

        if scheme not in ("http", "https"):
            raise ValueError("Unsupported URL scheme.")

        if not hostname:
            raise ValueError("URL has no valid hostname.")

        if parsed.username is not None or parsed.password is not None:
            raise ValueError("URL contains embedded username/password information.")

    except ValueError as exc:
        return {
            **_base_result("url", raw, t0),
            "verdict": "Invalid",
            "reasons": [f"Invalid URL: {str(exc)}"],
        }

    domain = hostname.lower().rstrip(".")

    flags = []
    reasons = []
    score = 0.0

    if scheme != "https":
        flags.append("no_https")
        reasons.append("URL does not use HTTPS.")
        score += 0.20

    tld = domain.rsplit(".", 1)[-1] if "." in domain else ""

    if tld in SUSPICIOUS_TLDS:
        flags.append("suspicious_tld")
        reasons.append(
            f"Domain uses a TLD that may require extra caution: .{tld}."
        )
        score += 0.25

    if any(
        domain == shortener or domain.endswith("." + shortener)
        for shortener in SHORTENER_DOMAINS
    ):
        flags.append("url_shortener")
        reasons.append(
            "URL uses a link shortener. Its final destination is not verified."
        )
        score += 0.25

    try:
        ipaddress.ip_address(domain.strip("[]"))
        flags.append("raw_ip")
        reasons.append(
            "URL uses an IP address instead of a normal domain name."
        )
        score += 0.25
    except ValueError:
        pass

    hits = _keyword_hits(raw)

    if hits:
        flags.append("suspicious_keywords")
        reasons.append(
            "URL contains potentially deceptive keywords: "
            + ", ".join(hits[:5])
            + "."
        )
        score += min(0.10 + 0.04 * len(hits), 0.25)

    verdict, confidence, combined_score = _make_verdict(score)

    if not reasons:
        reasons.append(
            "No obvious URL risk indicators were detected. "
            "This does not prove that the website is safe."
        )

    return {
        "kind": "url",
        "url": raw,
        "domain": domain,
        "scheme": scheme,
        "port": port,
        "verdict": verdict,
        "confidence": confidence,
        "combined_score": combined_score,
        "fake_probability": combined_score,
        "real_probability": round(1.0 - combined_score, 4),
        "flags": flags,
        "reasons": reasons,
        "elapsed_ms": int((time.time() - t0) * 1000),
    }


# ---------------- UPI ANALYSIS ----------------

def analyze_upi(upi_str: str) -> Dict:
    t0 = time.time()
    raw = (upi_str or "").strip()

    try:
        parsed = urlparse(raw)

        if parsed.scheme.lower() != "upi":
            raise ValueError("Invalid UPI scheme.")

        qs = parse_qs(parsed.query, max_num_fields=30)

    except (ValueError, TypeError):
        return {
            **_base_result("upi", raw, t0),
            "verdict": "Invalid",
            "reasons": ["Invalid UPI payment URI."],
        }

    pa = (qs.get("pa", [""])[0] or "").strip()
    pn = (qs.get("pn", [""])[0] or "").strip()
    am = (qs.get("am", [""])[0] or "").strip()
    tn = (qs.get("tn", [""])[0] or "").strip()

    flags = []
    reasons = []
    score = 0.0

    # Basic UPI ID validation.
    upi_valid = bool(
        re.fullmatch(
            r"[A-Za-z0-9._-]{1,100}@[A-Za-z0-9.-]{2,50}",
            pa
        )
    )

    if not upi_valid:
        flags.append("invalid_upi_id")
        reasons.append(
            "UPI payment URI does not contain a valid-looking UPI ID."
        )
        score += 0.50

    else:
        handle = pa.rsplit("@", 1)[-1].lower()

        if handle not in COMMON_UPI_HANDLES:
            flags.append("uncommon_upi_handle")
            reasons.append(
                f"UPI handle '@{handle}' is not in the common handle list. "
                "This alone does not mean it is fraudulent."
            )
            score += 0.15

    # Amount validation.
    if am:
        try:
            amount = Decimal(am)

            if not amount.is_finite() or amount <= 0:
                raise InvalidOperation

            if amount > Decimal("100000000"):
                raise InvalidOperation

            reasons.append(
                f"QR contains a pre-filled amount of ₹{am}. "
                "Verify the amount before authorizing payment."
            )

        except (InvalidOperation, ValueError):
            flags.append("invalid_amount")
            reasons.append("QR contains an invalid payment amount.")
            score += 0.25

    # Suspicious text indicators.
    hits = _keyword_hits(f"{pn} {tn}")

    if hits:
        flags.append("suspicious_upi_text")
        reasons.append(
            "Payee name or payment note contains cautionary keywords: "
            + ", ".join(hits[:5])
            + "."
        )
        score += min(0.15 + 0.05 * len(hits), 0.30)

    verdict, confidence, combined_score = _make_verdict(
        score, upi=True
    )

    reasons.append(
        "Always verify the recipient's name and UPI ID in your payment "
        "app before entering your UPI PIN. This scan cannot verify "
        "the account owner's identity."
    )

    return {
        "kind": "upi",
        "upi_id": pa,
        "payee_name": pn or "Unknown",
        "amount": am or None,
        "note": tn or None,
        "verdict": verdict,
        "confidence": confidence,
        "combined_score": combined_score,
        "fake_probability": combined_score,
        "real_probability": round(1.0 - combined_score, 4),
        "flags": flags,
        "reasons": reasons,
        "elapsed_ms": int((time.time() - t0) * 1000),
    }


# ---------------- QR DECODING ----------------

def _decode_with_opencv(cv_img: np.ndarray) -> Optional[str]:
    detector = cv2.QRCodeDetector()

    try:
        data, _, _ = detector.detectAndDecode(cv_img)
        if data:
            return data.strip()
    except Exception:
        pass

    try:
        ok, decoded_info, _, _ = detector.detectAndDecodeMulti(cv_img)

        if ok and decoded_info:
            for item in decoded_info:
                if item and item.strip():
                    return item.strip()

    except Exception:
        pass

    return None


def _decode_with_pyzbar(cv_img: np.ndarray) -> Optional[str]:
    if not HAS_PYZBAR:
        return None

    try:
        results = zbar_decode(cv_img)

        for result in results:
            text = result.data.decode(
                "utf-8", errors="replace"
            ).strip()

            if text:
                return text

    except Exception:
        pass

    return None


def _load_image(img) -> Image.Image:
    if isinstance(img, (bytes, bytearray)):
        if len(img) > MAX_IMAGE_BYTES:
            raise ValueError("QR image exceeds the 15 MB size limit.")

        img = Image.open(io.BytesIO(img))

    elif not isinstance(img, Image.Image):
        raise ValueError(
            "Unsupported image input. Provide image bytes or a PIL image."
        )

    if img.width <= 0 or img.height <= 0:
        raise ValueError("Invalid image dimensions.")

    if img.width * img.height > MAX_IMAGE_PIXELS:
        raise ValueError("Image dimensions exceed the allowed pixel limit.")

    return img.convert("RGB")


def decode_qr_robust(img) -> Optional[str]:
    """Multi-pass QR decoder for photos and screenshots."""

    try:
        image = _load_image(img)
    except (ValueError, UnidentifiedImageError, OSError):
        raise

    rgb = np.array(image)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape[:2]

    candidates = [bgr, gray]

    # Resize only when useful.
    if max(h, w) < 1200:
        candidates.append(
            cv2.resize(
                gray,
                None,
                fx=2.0,
                fy=2.0,
                interpolation=cv2.INTER_CUBIC,
            )
        )
    elif max(h, w) > 2500:
        candidates.append(
            cv2.resize(
                gray,
                None,
                fx=0.5,
                fy=0.5,
                interpolation=cv2.INTER_AREA,
            )
        )

    # Otsu threshold.
    _, otsu = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    candidates.append(otsu)

    # Adaptive threshold.
    if min(h, w) >= 31:
        adaptive = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            5,
        )
        candidates.append(adaptive)

    # Sharpen.
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0],
    ])

    candidates.append(cv2.filter2D(gray, -1, kernel))

    # White border.
    padded = cv2.copyMakeBorder(
        gray,
        40, 40, 40, 40,
        cv2.BORDER_CONSTANT,
        value=255,
    )
    candidates.append(padded)

    for candidate in candidates:
        result = _decode_with_pyzbar(candidate)

        if result:
            return result[:MAX_QR_CONTENT_LENGTH]

        result = _decode_with_opencv(candidate)

        if result:
            return result[:MAX_QR_CONTENT_LENGTH]

    return None


# ---------------- QR ANALYSIS ----------------

def analyze_qr(img) -> Dict:
    t0 = time.time()

    decoded = decode_qr_robust(img)

    if not decoded:
        raise ValueError(
            "No readable QR code found in the image."
        )

    if len(decoded) > MAX_QR_CONTENT_LENGTH:
        raise ValueError("QR content exceeds the allowed length.")

    low = decoded.strip().lower()

    if low.startswith("upi://"):
        details = analyze_upi(decoded)

    elif low.startswith(("http://", "https://", "www.")):
        details = analyze_url(decoded)

    else:
        details = {
            "kind": "text",
            "verdict": "Unverified",
            "confidence": 0.0,
            "combined_score": 0.0,
            "flags": ["non_url_content"],
            "reasons": [
                "QR contains text or non-URL data. "
                "Its meaning and safety have not been verified."
            ],
        }

    return {
        "kind": "qr",
        "decoded_content": decoded,
        "verdict": details.get("verdict", "Unverified"),
        "confidence": details.get("confidence", 0.0),
        "combined_score": details.get("combined_score", 0.0),
        "flags": details.get("flags", []),
        "reasons": details.get("reasons", []),
        "details": details,
        "elapsed_ms": int((time.time() - t0) * 1000),
    }
