from typing import Optional, List
from pydantic import BaseModel, Field

class ETARequest(BaseModel):
    source_center: str = Field(..., description="Origin hub center ID (e.g., IND000000ACB)")
    destination_center: str = Field(..., description="Destination hub center ID (e.g., IND562132AAA)")
    trip_osrm_time: float = Field(..., gt=0, description="OSRM estimated duration in minutes")
    trip_osrm_distance: float = Field(..., gt=0, description="OSRM estimated distance in km")
    route_type: str = Field("Carting", description="'FTL' or 'Carting'")
    hour: int = Field(12, ge=0, le=23, description="Hour of departure (0-23)")
    dayofweek: int = Field(2, ge=0, le=6, description="Day of week (0=Mon, 6=Sun)")
    month: int = Field(9, ge=1, le=12, description="Month (1-12)")
    n_legs: int = Field(1, ge=1, description="Number of legs in the trip")
    n_segments: int = Field(2, ge=1, description="Number of segments in the trip")
    src_state: Optional[str] = Field("UNK", description="Origin state name")
    dst_state: Optional[str] = Field("UNK", description="Destination state name")
    src_city: Optional[str] = Field("UNK", description="Origin city name")
    dst_city: Optional[str] = Field("UNK", description="Destination city name")
    model: str = Field(
        "graphsage",
        description="Live ETA architecture: 'graphsage' (trained GraphSAGE lane model)",
    )

class ETAResponse(BaseModel):
    predicted_eta_minutes: float
    osrm_reference_minutes: float
    estimated_delay_minutes: float
    delay_probability: Optional[float] = None
    is_delayed: Optional[bool] = None
    delay_ratio: Optional[float] = None
    model_used: str
    eta_p10_minutes: Optional[float] = None
    eta_p90_minutes: Optional[float] = None
    risk_level: Optional[str] = None
    model_available: bool = True
    message: Optional[str] = None

class BatchETARequest(BaseModel):
    trips: List[ETARequest]

class BatchETAResponse(BaseModel):
    predictions: List[ETAResponse]
    total: int

class ModelMetric(BaseModel):
    Model: str
    MAE: float
    RMSE: float
    R2: float
    MAPE: Optional[float] = None
    Within_15pct: Optional[float] = None
