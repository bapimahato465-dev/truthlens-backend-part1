"""Pydantic response models (the frontend contract)."""
from pydantic import BaseModel, Field


class ExifInfo(BaseModel):
    present: bool
    fields: dict[str, str] = Field(default_factory=dict)
    flags: list[str] = Field(default_factory=list)
    score: float


class ElaInfo(BaseModel):
    score: float
    image: str | None = None  # data URL


class ImageAnalysis(BaseModel):
    id: int | None = None
    kind: str = "image"
    filename: str | None = None
    verdict: str
    confidence: float
    combined_score: float
    fake_probability: float
    real_probability: float
    face_detected: bool
    face_box: list[int] | None = None  # [x, y, w, h] on the original image
    heatmap: str | None = None  # Grad-CAM overlay, data URL
    ela: ElaInfo
    exif: ExifInfo
    reasons: list[str]
    model_id: str
    elapsed_ms: int


class HistoryItem(BaseModel):
    id: int
    created_at: str
    kind: str
    filename: str | None = None
    verdict: str
    confidence: float
