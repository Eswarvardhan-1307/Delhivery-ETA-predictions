from fastapi import APIRouter
from backend.services.model_service import get_models_overview, get_model_comparison_metrics

router = APIRouter(prefix="/models", tags=["Models"])

@router.get("")
@router.get("/")
def list_models():
    """Returns overview and status of all registered ML models."""
    return get_models_overview()

@router.get("/comparison")
def compare_models():
    """Returns out-of-sample benchmark comparison across all models."""
    return get_model_comparison_metrics()

