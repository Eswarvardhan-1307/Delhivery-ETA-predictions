from fastapi import APIRouter
from backend.schemas.scenario_schema import (
    HubInterventionRequest, HubInterventionResponse,
    AlternativeRouteRequest, AlternativeRouteResponse
)
from backend.services.scenario_service import (
    get_intervention_results,
    simulate_hub_intervention,
    simulate_alternative_routes,
)

router = APIRouter(prefix="/scenarios", tags=["What-If Scenarios"])

@router.get("/interventions")
def saved_interventions():
    """Returns precomputed intervention results from the supplied outputs."""
    return get_intervention_results()

@router.post("/hub-intervention", response_model=HubInterventionResponse)
def hub_intervention(request: HubInterventionRequest):
    """Rejects unsupported per-hub simulations instead of fabricating estimates."""
    return simulate_hub_intervention(request)

@router.post("/alternative-route", response_model=AlternativeRouteResponse)
def alternative_route(request: AlternativeRouteRequest):
    """Rejects route simulations when no route-prediction output is supplied."""
    return simulate_alternative_routes(request)
