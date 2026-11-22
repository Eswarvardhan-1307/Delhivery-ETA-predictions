from typing import List, Optional
from pydantic import BaseModel, Field

class HubInterventionRequest(BaseModel):
    hub_id: str = Field(..., description="Target hub ID to improve")
    efficiency_gain_pct: float = Field(..., ge=1, le=100, description="Percentage reduction in hub delay (e.g., 20)")
    scope: str = Field("hub_processing", description="'hub_processing' or 'all_departures'")

class HubInterventionResponse(BaseModel):
    hub_id: str
    hub_name: str
    efficiency_gain_pct: float
    affected_trips_estimate: int
    sla_improvement_pct: float
    delay_reduction_minutes_per_trip: float
    total_minutes_saved: float
    downstream_impact_multiplier: float
    confidence_interval_90: List[float]
    disclaimer: str = "Precomputed outputs only; no hub-specific estimate is available."

class AlternativeRouteRequest(BaseModel):
    source_center: str
    destination_center: str
    trip_osrm_distance: float
    trip_osrm_time: float
    route_type: str = "Carting"
    avoid_bottleneck_hubs: bool = True

class AlternativeRouteOption(BaseModel):
    route_name: str
    via_hubs: List[str]
    estimated_eta_minutes: float
    delay_probability: float
    risk_level: str
    variance_minutes: float

class AlternativeRouteResponse(BaseModel):
    source_center: str
    destination_center: str
    original_eta_minutes: float
    recommended_option: AlternativeRouteOption
    options: List[AlternativeRouteOption]
    disclaimer: str = "Route comparison using historical corridor performance."
