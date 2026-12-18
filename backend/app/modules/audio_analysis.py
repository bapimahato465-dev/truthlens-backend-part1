
"""
TruthLens - Advanced Audio Spoofing Heuristic Analyzer
Version: audio-v3

Features:
- 8-bit, 16-bit, 24-bit and 32-bit PCM WAV support
- Mono and multi-channel audio support
- Short-time acoustic feature extraction
- Spectral flatness analysis
- Zero-crossing rate analysis
- Energy variation analysis
- Silence and active speech estimation
- Input validation and memory protection
- Chunk-based feature extraction
- Processing time measurement

IMPORTANT:
This is a heuristic analyzer, NOT a trained neural
audio deepfake detection model.
"""

import io
import time
import wave

import numpy as np

from ..scoring import clamp01, verdict_from_score


MODEL_ID = "heuristic-audio-v3"

MAX_AUDIO_SIZE = 50 * 1024 * 1024
MAX_DURATION_SEC = 120
MIN_DURATION_SEC = 0.5

MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 192000

MAX_CHANNELS = 8

FRAME_DURATION = 0.025
HOP_DURATION = 0.010

SILENCE_THRESHOLD = 0.01
ACTIVE_THRESHOLD = 0.01


def _decode_pcm(raw: bytes, sampwidth: int) -> np.ndarray:
    """Decode integer PCM WAV data into float32 [-1, 1]."""

    if sampwidth == 1:

        x = np.frombuffer(raw, dtype=np.uint8)

        return (
            x.astype(np.float32) - 128.0
        ) / 128.0

    elif sampwidth == 2:

        x = np.frombuffer(raw, dtype="<i2")

        return x.astype(np.float32) / 32768.0

    elif sampwidth == 3:

        b = np.frombuffer(raw, dtype=np.uint8)

        if len(b) % 3 != 0:
            raise ValueError(
                "Corrupted 24-bit PCM audio."
            )

        b = b.reshape(-1, 3).astype(np.int32)

        x = (
            b[:, 0]
            | (b[:, 1] << 8)
            | (b[:, 2] << 16)
        )

        # Sign extension for signed 24-bit PCM.
        x = (x ^ 0x800000) - 0x800000

        return x.astype(np.float32) / 8388608.0

    elif sampwidth == 4:

        x = np.frombuffer(raw, dtype="<i4")

        return (
            x.astype(np.float32)
            / 2147483648.0
        )

    raise ValueError(
        "Unsupported WAV bit depth. "
        "Use 8, 16, 24 or 32-bit PCM."
    )


def _frame_features(
    samples: np.ndarray,
    sample_rate: int,
) -> dict:
    """Extract acoustic features in memory-efficient chunks."""

    frame_size = max(
        128,
        int(sample_rate * FRAME_DURATION),
    )

    hop_size = max(
        64,
        int(sample_rate * HOP_DURATION),
    )

    if len(samples) < frame_size:

        samples = np.pad(
            samples,
            (0, frame_size - len(samples)),
        )

    starts = np.arange(
        0,
        len(samples) - frame_size + 1,
        hop_size,
    )

    window = np.hanning(
        frame_size
    ).astype(np.float32)

    rms_values = []
    zcr_values = []
    flatness_values = []

    # Process only 256 frames at a time.
    batch_size = 256

    for start in range(0, len(starts), batch_size):

        batch_starts = starts[
            start:start + batch_size
        ]

        frames = np.stack([
            samples[i:i + frame_size]
            for i in batch_starts
        ])

        frame_rms = np.sqrt(
            np.mean(frames ** 2, axis=1) + 1e-12
        )

        active_mask = frame_rms > ACTIVE_THRESHOLD

        if not np.any(active_mask):
            continue

        active_frames = frames[active_mask]

        active_rms = frame_rms[active_mask]

        # Zero crossing rate.
        signs = np.signbit(active_frames)

        zcr = np.mean(
            signs[:, 1:] != signs[:, :-1],
            axis=1,
        )

        zcr_values.extend(zcr.tolist())

        # Short-time spectral flatness.
        windowed = active_frames * window

        spectrum = np.abs(
            np.fft.rfft(
                windowed,
                axis=1,
            )
        )[:, 1:] + 1e-12

        geo = np.exp(
            np.mean(
                np.log(spectrum),
                axis=1,
            )
        )

        arithmetic = np.mean(
            spectrum,
            axis=1,
        ) + 1e-12

        flatness = geo / arithmetic

        flatness_values.extend(
            flatness.tolist()
        )

        rms_values.extend(
            active_rms.tolist()
        )

    total_frames = len(starts)

    if not rms_values:

        return {
            "zcr": 0.0,
            "spectral_flatness": 0.0,
            "energy_std": 0.0,
            "energy_cv": 0.0,
            "active_ratio": 0.0,
            "frame_count": total_frames,
        }

    rms_array = np.asarray(
        rms_values,
        dtype=np.float32,
    )

    energy_mean = float(
        np.mean(rms_array)
    )

    energy_std = float(
        np.std(rms_array)
    )

    energy_cv = energy_std / (
        energy_mean + 1e-8
    )

    return {
        "zcr": float(np.mean(zcr_values)),

        "spectral_flatness": float(
            np.mean(flatness_values)
        ),

        "energy_std": energy_std,

        "energy_cv": float(energy_cv),

        "active_ratio": float(
            len(rms_values) / max(total_frames, 1)
        ),

        "frame_count": int(total_frames),
    }


def analyze_audio(audio_bytes: bytes) -> dict:
    """Analyze WAV audio for suspicious acoustic patterns."""

    t0 = time.perf_counter()

    # ----------------------------------
    # 1. Validate input
    # ----------------------------------

    if not isinstance(audio_bytes, bytes):

        raise ValueError(
            "Invalid audio input."
        )

    if not audio_bytes:

        raise ValueError(
            "Audio file is empty."
        )

    if len(audio_bytes) > MAX_AUDIO_SIZE:

        raise ValueError(
            "Audio file is too large. "
            "Maximum allowed size is 50 MB."
        )

    # ----------------------------------
    # 2. Read WAV metadata
    # ----------------------------------

    try:

        with wave.open(
            io.BytesIO(audio_bytes),
            "rb",
        ) as wf:

            channels = wf.getnchannels()

            sampwidth = wf.getsampwidth()

            sample_rate = wf.getframerate()

            n_frames = wf.getnframes()

            compression = wf.getcomptype()

            if compression != "NONE":

                raise ValueError(
                    "Compressed WAV is not supported. "
                    "Please upload PCM WAV."
                )

            if channels < 1 or channels > MAX_CHANNELS:

                raise ValueError(
                    "Unsupported number of audio channels."
                )

            if not (
                MIN_SAMPLE_RATE
                <= sample_rate
                <= MAX_SAMPLE_RATE
            ):

                raise ValueError(
                    "Unsupported audio sample rate."
                )

            if n_frames <= 0:

                raise ValueError(
                    "Audio file is empty."
                )

            duration_sec = (
                n_frames / float(sample_rate)
            )

            if duration_sec < MIN_DURATION_SEC:

                raise ValueError(
                    "Audio must be at least 0.5 seconds long."
                )

            if duration_sec > MAX_DURATION_SEC:

                raise ValueError(
                    "Audio is too long. "
                    "Maximum duration is 120 seconds."
                )

            expected_bytes = (
                n_frames * channels * sampwidth
            )

            if expected_bytes > MAX_AUDIO_SIZE:

                raise ValueError(
                    "Audio data exceeds the allowed size."
                )

            raw = wf.readframes(n_frames)

            if len(raw) != expected_bytes:

                raise ValueError(
                    "Audio data is incomplete or corrupted."
                )

    except ValueError:

        raise

    except Exception as exc:

        raise ValueError(
            "Invalid or unsupported WAV file. "
            "Please upload a valid PCM WAV."
        ) from exc

    # ----------------------------------
    # 3. Decode PCM
    # ----------------------------------

    samples = _decode_pcm(
        raw,
        sampwidth,
    )

    expected_samples = n_frames * channels

    if len(samples) != expected_samples:

        raise ValueError(
            "Audio sample count mismatch."
        )

    # ----------------------------------
    # 4. Convert to mono
    # ----------------------------------

    if channels > 1:

        samples = samples.reshape(
            -1,
            channels,
        ).mean(axis=1)

    samples = np.asarray(
        samples,
        dtype=np.float32,
    )

    if not np.all(np.isfinite(samples)):

        raise ValueError(
            "Audio contains invalid sample values."
        )

    samples = np.clip(
        samples,
        -1.0,
        1.0,
    )

    # ----------------------------------
    # 5. Basic audio features
    # ----------------------------------

    rms = float(
        np.sqrt(
            np.mean(samples ** 2) + 1e-12
        )
    )

    silence_ratio = float(
        np.mean(
            np.abs(samples) < SILENCE_THRESHOLD
        )
    )

    # ----------------------------------
    # 6. Advanced acoustic features
    # ----------------------------------

    features = _frame_features(
        samples,
        sample_rate,
    )

    zcr = features["zcr"]

    flatness = features["spectral_flatness"]

    energy_std = features["energy_std"]

    energy_cv = features["energy_cv"]

    active_ratio = features["active_ratio"]

    # ----------------------------------
    # 7. Reliability assessment
    # ----------------------------------

    reliability_warnings = []

    if rms < 0.005:

        reliability_warnings.append(
            "Audio volume is extremely low."
        )

    if active_ratio < 0.15:

        reliability_warnings.append(
            "Very little active audio was detected."
        )

    if silence_ratio > 0.80:

        reliability_warnings.append(
            "Most of the recording contains silence."
        )

    if features["frame_count"] < 20:

        reliability_warnings.append(
            "Too few audio frames for reliable analysis."
        )

    reliability = (
        "low"
        if reliability_warnings
        else "normal"
    )

    # ----------------------------------
    # 8. Conservative heuristic scoring
    # ----------------------------------

    score = 0.10

    reasons = []

    if flatness > 0.50:

        score += 0.12

        reasons.append(
            "High short-time spectral flatness detected."
        )

    if (
        energy_cv < 0.08
        and rms > 0.02
        and active_ratio > 0.80
    ):

        score += 0.10

        reasons.append(
            "Unusually consistent frame-level energy detected."
        )

    if zcr > 0.30:

        score += 0.08

        reasons.append(
            "Elevated zero-crossing activity detected."
        )

    if not reasons:

        reasons.append(
            "No strong suspicious acoustic patterns detected."
        )

    if reliability_warnings:

        reasons.append(
            "Audio quality limitations may affect this analysis."
        )

    # ----------------------------------
    # 9. Final score
    # ----------------------------------

    combined = clamp01(score)

    verdict, confidence = verdict_from_score(
        combined
    )

    # ----------------------------------
    # 10. Return result
    # ----------------------------------

    return {

        "kind": "audio",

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
        # These are heuristic scores, NOT calibrated probabilities.
        "fake_probability": round(
            combined,
            4,
        ),

        "real_probability": round(
            1.0 - combined,
            4,
        ),

        "score_type": "heuristic_risk_score",

        "reliability": reliability,

        "reliability_warnings": reliability_warnings,

        "duration_sec": round(
            duration_sec,
            2,
        ),

        "sample_rate": sample_rate,

        "channels": channels,

        "features": {

            "rms": round(rms, 4),

            "silence_ratio": round(
                silence_ratio,
                4,
            ),

            "zero_crossing_rate": round(
                zcr,
                4,
            ),

            "spectral_flatness": round(
                flatness,
                4,
            ),

            "energy_std": round(
                energy_std,
                4,
            ),

            "energy_cv": round(
                energy_cv,
                4,
            ),

            "active_ratio": round(
                active_ratio,
                4,
            ),

            "frame_count": features["frame_count"],
        },

        "reasons": reasons,

        "model_id": MODEL_ID,

        "elapsed_ms": int(
            (
                time.perf_counter() - t0
            ) * 1000
        ),

        "disclaimer": (
            "Heuristic acoustic analysis only. "
            "This result does not prove whether audio "
            "is AI-generated or authentic."
        ),
    }
