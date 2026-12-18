from collections import Counter

from fastapi import APIRouter

from ..db import list_analyses

router = APIRouter(prefix="/api", tags=["stats"])


@router.get("/stats")
def get_stats():
    try:
        items = list_analyses(limit=1000)
    except TypeError:
        items = list_analyses()

    # Handle case where db helper returns a dict wrapper
    if isinstance(items, dict):
        items = items.get("items", [])

    total = len(items)
    verdict_counts = Counter()
    kind_counts = Counter()

    for it in items:
        if not isinstance(it, dict):
            continue
        verdict = (it.get("verdict") or "Unknown").strip()
        kind = (it.get("kind") or it.get("type") or "unknown").strip()
        verdict_counts[verdict] += 1
        kind_counts[kind] += 1

    fake_count = sum(v for k, v in verdict_counts.items() if "fake" in k.lower())
    suspicious_count = sum(v for k, v in verdict_counts.items() if "suspicious" in k.lower())
    real_count = sum(v for k, v in verdict_counts.items() if "real" in k.lower())

    most_checked = kind_counts.most_common(1)[0][0] if kind_counts else None

    return {
        "total_scans": total,
        "summary": {
            "real": real_count,
            "suspicious": suspicious_count,
            "fake": fake_count,
        },
        "by_verdict": dict(verdict_counts),
        "by_kind": dict(kind_counts),
        "most_checked_modality": most_checked,
    }