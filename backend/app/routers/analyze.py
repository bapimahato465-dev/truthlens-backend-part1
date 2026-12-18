import io
import os
from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel

from ..config import MAX_IMAGE_BYTES, MAX_IMAGE_MB, MAX_IMAGE_PIXELS
from ..db import save_analysis
from ..modules.audio_analysis import analyze_audio
from ..modules.image_analysis import analyze_image
from ..modules.pdf_analysis import analyze_pdf
from ..modules.provenance_analysis import analyze_provenance
from ..modules.social_analysis import analyze_social_post
from ..modules.text_analysis import analyze_text
from ..modules.url_qr_analysis import analyze_qr, analyze_url
from ..modules.video_analysis import analyze_video
from ..schemas import ImageAnalysis

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
MAX_VIDEO_MB = 50
MAX_VIDEO_BYTES = MAX_VIDEO_MB * 1024 * 1024
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

MAX_AUDIO_MB = 20
MAX_AUDIO_BYTES = MAX_AUDIO_MB * 1024 * 1024

MAX_PDF_MB = 15
MAX_PDF_BYTES = MAX_PDF_MB * 1024 * 1024

router = APIRouter(prefix="/api/analyze", tags=["analyze"])


class TextRequest(BaseModel):
    text: str


class UrlRequest(BaseModel):
    url: str


@router.post("/image", response_model=ImageAnalysis)
def analyze_image_endpoint(file: UploadFile = File(...)):
    data = file.file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"Image is larger than {MAX_IMAGE_MB} MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        raise HTTPException(400, "Invalid or unsupported image file")

    result = analyze_image(img)
    result["filename"] = file.filename
    result["id"] = save_analysis("image", file.filename, result["verdict"], result["confidence"], result)
    return result


@router.post("/video")
def analyze_video_endpoint(file: UploadFile = File(...)):
    filename = file.filename or "video.mp4"
    _, ext = os.path.splitext(filename.lower())
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(400, f"Unsupported video format. Allowed: {', '.join(sorted(ALLOWED_VIDEO_EXTS))}")

    data = file.file.read(MAX_VIDEO_BYTES + 1)
    if len(data) > MAX_VIDEO_BYTES:
        raise HTTPException(413, f"Video is larger than {MAX_VIDEO_MB} MB")

    try:
        result = analyze_video(data, suffix=ext)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"Video analysis failed: {e}")

    result["filename"] = filename
    result["id"] = save_analysis("video", filename, result["verdict"], result["confidence"], result)
    return result


@router.post("/text")
def analyze_text_endpoint(payload: TextRequest):
    try:
        result = analyze_text(payload.text)
    except ValueError as e:
        raise HTTPException(400, str(e))

    label = payload.text.strip()[:60]
    result["filename"] = label
    result["id"] = save_analysis("text", label, result["verdict"], result["confidence"], result)
    return result


@router.post("/audio")
def analyze_audio_endpoint(file: UploadFile = File(...)):
    filename = file.filename or "audio.wav"
    _, ext = os.path.splitext(filename.lower())
    if ext != ".wav":
        raise HTTPException(400, "Only .wav audio files are supported in this lightweight version.")

    data = file.file.read(MAX_AUDIO_BYTES + 1)
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, f"Audio is larger than {MAX_AUDIO_MB} MB")

    try:
        result = analyze_audio(data)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"Audio analysis failed: {e}")

    result["filename"] = filename
    result["id"] = save_analysis("audio", filename, result["verdict"], result["confidence"], result)
    return result


@router.post("/pdf")
def analyze_pdf_endpoint(file: UploadFile = File(...)):
    filename = file.filename or "document.pdf"
    _, ext = os.path.splitext(filename.lower())
    if ext != ".pdf":
        raise HTTPException(400, "Only .pdf files are supported.")

    data = file.file.read(MAX_PDF_BYTES + 1)
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(413, f"PDF is larger than {MAX_PDF_MB} MB")

    try:
        result = analyze_pdf(data)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"PDF analysis failed: {e}")

    result["filename"] = filename
    result["id"] = save_analysis("pdf", filename, result["verdict"], result["confidence"], result)
    return result


@router.post("/url")
def analyze_url_endpoint(payload: UrlRequest):
    try:
        result = analyze_url(payload.url)
    except ValueError as e:
        raise HTTPException(400, str(e))

    label = result["domain"][:60]
    result["filename"] = label
    result["id"] = save_analysis("url", label, result["verdict"], result["confidence"], result)
    return result


@router.post("/qr")
def analyze_qr_endpoint(file: UploadFile = File(...)):
    filename = file.filename or "qr.png"
    data = file.file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"Image is larger than {MAX_IMAGE_MB} MB")

    try:
        result = analyze_qr(data)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"QR analysis failed: {e}")

    result["filename"] = filename
    result["id"] = save_analysis("qr", filename, result["verdict"], result["confidence"], result)
    return result


@router.post("/social-post")
def analyze_social_post_endpoint(
    caption: str = Form(""),
    file: Optional[UploadFile] = File(None),
):
    img = None
    filename = "social_post"

    if file is not None and file.filename:
        data = file.file.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, f"Image is larger than {MAX_IMAGE_MB} MB")
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
            filename = file.filename
        except Exception:
            raise HTTPException(400, "Invalid or unsupported image file")
    elif caption.strip():
        filename = caption.strip()[:60]

    try:
        result = analyze_social_post(img=img, caption=caption)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"Social post analysis failed: {e}")

    result["filename"] = filename
    result["id"] = save_analysis("social_post", filename, result["verdict"], result["confidence"], result)
    return result


@router.post("/provenance")
def analyze_provenance_endpoint(file: UploadFile = File(...)):
    filename = file.filename or "file"
    data = file.file.read(MAX_PDF_BYTES + 1)
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(413, f"File is larger than {MAX_PDF_MB} MB")

    try:
        result = analyze_provenance(data, filename=filename)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"Provenance check failed: {e}")

    result["id"] = save_analysis("provenance", filename, result["verdict"], result["confidence"], result)
    return result


@router.post("/batch")
def analyze_batch_endpoint(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(400, "Please upload at least one file.")
    if len(files) > 10:
        raise HTTPException(400, "Maximum 10 files allowed per batch.")

    results = []
    summary = {
        "total": len(files),
        "processed": 0,
        "failed": 0,
        "verdicts": {},
    }

    image_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    for f in files:
        filename = f.filename or "unknown"
        _, ext = os.path.splitext(filename.lower())
        item = {"filename": filename}

        try:
            if ext in image_exts:
                data = f.file.read(MAX_IMAGE_BYTES + 1)
                if len(data) > MAX_IMAGE_BYTES:
                    raise ValueError(f"Image is larger than {MAX_IMAGE_MB} MB")
                img = Image.open(io.BytesIO(data))
                img.load()
                res = analyze_image(img)
                kind = "image"
            elif ext == ".pdf":
                data = f.file.read(MAX_PDF_BYTES + 1)
                if len(data) > MAX_PDF_BYTES:
                    raise ValueError(f"PDF is larger than {MAX_PDF_MB} MB")
                res = analyze_pdf(data)
                kind = "pdf"
            elif ext == ".wav":
                data = f.file.read(MAX_AUDIO_BYTES + 1)
                if len(data) > MAX_AUDIO_BYTES:
                    raise ValueError(f"Audio is larger than {MAX_AUDIO_MB} MB")
                res = analyze_audio(data)
                kind = "audio"
            elif ext in ALLOWED_VIDEO_EXTS:
                data = f.file.read(MAX_VIDEO_BYTES + 1)
                if len(data) > MAX_VIDEO_BYTES:
                    raise ValueError(f"Video is larger than {MAX_VIDEO_MB} MB")
                res = analyze_video(data, suffix=ext)
                kind = "video"
            else:
                raise ValueError(f"Unsupported file type: {ext or 'unknown'}")

            res["filename"] = filename
            res["id"] = save_analysis(kind, filename, res["verdict"], res["confidence"], res)

            verdict = res["verdict"]
            summary["processed"] += 1
            summary["verdicts"][verdict] = summary["verdicts"].get(verdict, 0) + 1

            item.update({
                "status": "ok",
                "kind": kind,
                "verdict": verdict,
                "confidence": res["confidence"],
                "combined_score": res["combined_score"],
                "id": res["id"],
            })
        except Exception as e:
            summary["failed"] += 1
            item.update({"status": "error", "error": str(e)})

        results.append(item)

    return {
        "kind": "batch",
        "summary": summary,
        "results": results,
    }