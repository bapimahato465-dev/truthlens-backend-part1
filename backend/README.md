# TruthLens backend

Multimodal misinformation & deepfake detection API. This drop contains the backend skeleton and the **image module**.

## Run
```bash
cd backend
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
PRELOAD_MODELS=1 uvicorn app.main:app --reload --port 8000
```
First start downloads the model from HuggingFace (about 350 MB). Docs: http://localhost:8000/docs

## Try it
```bash
curl -F "file=@face.jpg" http://localhost:8000/api/analyze/image
curl http://localhost:8000/api/history
```

## Tests (no model download needed)
```bash
python -m pytest -q
```

## Layout
```
app/
  main.py            FastAPI app, CORS, lifespan
  config.py          env-driven settings (model id, thresholds, limits)
  scoring.py         score -> verdict/confidence (shared with the future fusion engine)
  db.py              SQLite history
  schemas.py         response models
  routers/           analyze.py (image now; video/text next), history.py
  modules/
    faces.py         OpenCV face detection + crop (reused by video)
    forensics.py     ELA + EXIF/metadata checks
    image_detector.py  ViT classifier + Grad-CAM
    image_analysis.py  image pipeline and combined score
```

## How the image score works
`combined = 0.85 * ViT fake prob + 0.10 * ELA + 0.05 * metadata`. If no face is found the score is pulled toward 0.5,
because the pretrained classifier is face-centric. ELA and metadata are weak hints (re-saved real photos trip them too).
Thresholds: >= 0.70 Likely Fake, >= 0.40 Suspicious, else Real (override with env vars).
