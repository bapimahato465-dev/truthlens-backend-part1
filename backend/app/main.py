from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .db import init_db
from .routers import analyze, history, report, stats

app = FastAPI(title="TruthLens API", version="1.0.0")

# CORS allow karta hai ki tumhara frontend (Go Live) backend se baat kar sake
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/")
def root():
    return {"status": "ok", "service": "TruthLens API"}


# Saare routers register kar rahe hain
app.include_router(analyze.router)
app.include_router(history.router)
app.include_router(report.router)
app.include_router(stats.router)