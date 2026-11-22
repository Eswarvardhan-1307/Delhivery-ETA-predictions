from fastapi import APIRouter
from backend.services.dashboard_service import get_dashboard_summary, get_dashboard_performance

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])

@router.get("/summary")
def summary():
    """Returns high-level network operational indicators."""
    return get_dashboard_summary()

@router.get("/performance")
def performance():
    """Returns breakdown of delay ratio across daytime and modes."""
    return get_dashboard_performance()

