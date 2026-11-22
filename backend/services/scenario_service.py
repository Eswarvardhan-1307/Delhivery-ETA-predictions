import json
from typing import Any, Dict, List

from fastapi import HTTPException

from backend.schemas.scenario_schema import (
    HubInterventionRequest,
    HubInterventionResponse,
    AlternativeRouteRequest,
    AlternativeRouteResponse,
)
from backend.services.output_data import load_csv_output

def get_intervention_results() -> List[Dict[str, Any]]:
    frame = load_csv_output("intervention_simulation.csv")
    required = {
        "intervention", "rate", "minutes_saved", "ms_lo", "ms_hi",
        "per_trip_min", "delayed_pp_drop", "pp_lo", "pp_hi", "legs_targeted",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"intervention_simulation.csv is missing columns: {sorted(missing)}")
    return json.loads(frame.to_json(orient="records"))

def simulate_hub_intervention(req: HubInterventionRequest) -> HubInterventionResponse:
    raise HTTPException(
        status_code=503,
        detail=(
            "The supplied outputs contain only precomputed network-wide intervention results; "
            "they do not support hub-specific simulations."
        ),
    )

def simulate_alternative_routes(req: AlternativeRouteRequest) -> AlternativeRouteResponse:
    raise HTTPException(
        status_code=503,
        detail="The supplied outputs do not contain alternative-route predictions.",
    )
