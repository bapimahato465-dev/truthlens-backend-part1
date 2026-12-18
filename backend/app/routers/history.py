from fastapi import APIRouter, HTTPException, Query

from ..db import delete_analysis, get_analysis, list_analyses
from ..schemas import HistoryItem

router = APIRouter(prefix="/api/history", tags=["history"])


@router.get("", response_model=list[HistoryItem])
def history(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
    return list_analyses(limit, offset)


@router.get("/{analysis_id}")
def history_detail(analysis_id: int):
    item = get_analysis(analysis_id)
    if item is None:
        raise HTTPException(404, "Analysis not found")
    return item


@router.delete("/{analysis_id}")
def history_delete(analysis_id: int):
    if not delete_analysis(analysis_id):
        raise HTTPException(404, "Analysis not found")
    return {"deleted": analysis_id}
