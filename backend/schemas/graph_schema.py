from typing import List, Optional, Dict, Any
from pydantic import BaseModel

class HubNode(BaseModel):
    hub_id: str
    name: str
    throughput: float
    avg_delay_ratio: float
    delay_burden: float
    betweenness: float
    bottleneck_score: float
    priority: Optional[float] = None
    state: Optional[str] = "UNK"
    city: Optional[str] = "UNK"

class CorridorEdge(BaseModel):
    source: str
    destination: str
    src_name: Optional[str] = None
    dst_name: Optional[str] = None
    n_trips: int
    mean_dist: float
    mean_osrm: float
    mean_actual: float
    mean_delay: float
    mean_ratio: float
    delay_burden: float
    carting_share: Optional[float] = 0.0

class NetworkGraphResponse(BaseModel):
    total_nodes: int
    total_edges: int
    html_content: str

class HubListResponse(BaseModel):
    total: int
    hubs: List[HubNode]

class CorridorListResponse(BaseModel):
    total: int
    corridors: List[CorridorEdge]

class CentralityMetrics(BaseModel):
    hub_id: str
    name: str
    betweenness: float
    in_degree: int
    out_degree: int
    delay_ratio: float
    delay_burden: float
