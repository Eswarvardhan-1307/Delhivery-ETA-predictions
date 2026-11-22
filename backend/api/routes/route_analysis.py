from fastapi import APIRouter
from backend.services.route_analysis_service import get_ftl_vs_carting_comparison

router = APIRouter(prefix="/routes", tags=["Route Analysis"])

@router.get("/ftl-vs-carting")
def ftl_vs_carting():
    """Contrasts performance between Full Truckload (FTL) and Carting routing."""
    return get_ftl_vs_carting_comparison()

