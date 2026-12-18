# TruthLens — Multi-Modal Content Authenticity Verification

**TruthLens** is a FastAPI-based backend and web application designed to verify the authenticity of multi-modal digital content—helping detect manipulated or suspicious media, documents, and links.

## Features
- **Multi-Modal Analysis:** Supports verification for images, videos, voice/audio, text, PDF/documents, QR codes, URLs, provenance, and social media posts.
- **Batch Verification:** Analyze multiple items in one workflow.
- **Report Generation:** Export verification results as PDF reports.
- **Database Storage:** Backed by Supabase PostgreSQL (and SQLite for local setups).

## Project Structure
- `backend/` — FastAPI server, API endpoints, and analysis logic
- `frontend/` — Web interface for interacting with TruthLens
- `start_truthlens.bat` — Quick-start script for Windows

## How to Run Locally (Windows)
1. Clone the repository:
   ```bash
   git clone [https://github.com/bapimahato465-dev/truthlens-backend-part1.git](https://github.com/bapimahato465-dev/truthlens-backend-part1.git)
   cd truthlens-backend-part1
