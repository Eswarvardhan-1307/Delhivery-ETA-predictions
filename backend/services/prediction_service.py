import json
from typing import List
from backend.schemas.prediction_schema import ETARequest, ETAResponse
from backend.ml.model_loader import ModelRegistry
from backend.ml.inference import predict_eta
from backend.services.output_data import load_parquet_output

def run_single_prediction(request: ETARequest) -> ETAResponse:
    registry = ModelRegistry.get_instance()
    return predict_eta(request, registry)

def run_batch_prediction(requests: List[ETARequest]) -> List[ETAResponse]:
    registry = ModelRegistry.get_instance()
    return [predict_eta(req, registry) for req in requests]

def get_model_comparison_metrics() -> List[dict]:
    registry = ModelRegistry.get_instance()
    return registry.model_metrics

def get_saved_test_predictions(limit: int) -> List[dict]:
    predictions = load_parquet_output(
        "test_predictions.parquet",
        columns=(
            "trip_uuid", "source_name", "destination_name", "route_type",
            "trip_osrm_time", "eta_minutes", "eta_pred", "eta_p10", "eta_p90",
            "delay_prob", "delay_flag", "risk",
        ),
    )
    return json.loads(predictions.head(limit).to_json(orient="records"))
