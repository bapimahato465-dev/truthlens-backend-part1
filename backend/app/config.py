"""Central configuration. Everything can be overridden with environment variables."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("DB_PATH", BASE_DIR / "data" / "truthlens.db"))

# Pretrained ViT deepfake classifier from the HuggingFace Hub (swap via env if you like).
IMAGE_MODEL_ID = os.getenv("IMAGE_MODEL_ID", "dima806/deepfake_vs_real_image_detection")

MAX_IMAGE_MB = int(os.getenv("MAX_IMAGE_MB", "15"))
MAX_IMAGE_BYTES = MAX_IMAGE_MB * 1024 * 1024
MAX_IMAGE_PIXELS = 50_000_000  # decompression-bomb guard

CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")]

# Verdict thresholds on a 0..1 "fakeness" score
FAKE_THRESHOLD = float(os.getenv("FAKE_THRESHOLD", "0.70"))
SUSPICIOUS_THRESHOLD = float(os.getenv("SUSPICIOUS_THRESHOLD", "0.40"))

PRELOAD_MODELS = os.getenv("PRELOAD_MODELS", "0") == "1"
