from typing import List
from fastapi import APIRouter, Query
from backend.schemas.prediction_schema import ETARequest, ETAResponse, BatchETARequest, BatchETAResponse
from backend.services.prediction_service import (
    run_single_prediction, run_batch_prediction, get_model_comparison_metrics,
    get_saved_test_predictions,
)

router = APIRouter(prefix="/prediction", tags=["ETA Prediction"])

@router.post("/eta", response_model=ETAResponse)
def predict_eta_endpoint(request: ETARequest):
    """
    Predict shipment ETA with the trained GraphSAGE corridor-delay model.
    """
    return run_single_prediction(request)

@router.post("/batch", response_model=BatchETAResponse)
def predict_batch_endpoint(request: BatchETARequest):
    """Batch ETA inference for multiple shipments/trips."""
    results = run_batch_prediction(request.trips)
    return BatchETAResponse(predictions=results, total=len(results))

@router.get("/model-comparison")
def model_comparison():
    """Returns actual test evaluation metrics across all implemented models."""
    return get_model_comparison_metrics()

@router.get("/test-results")
def saved_test_results(limit: int = Query(default=10, ge=1, le=500)):
    """Returns saved model predictions from the supplied held-out test output."""
    return get_saved_test_predictions(limit)
