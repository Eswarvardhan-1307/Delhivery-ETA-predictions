from fastapi import APIRouter, Query
from backend.services.bottleneck_service import get_top_bottlenecks, get_delayed_corridors, get_centrality_data

router = APIRouter(prefix="/bottlenecks", tags=["Bottleneck Analysis"])

@router.get("/top-hubs")
def top_hubs(limit: int = Query(10, ge=1, le=50)):
    """Returns top bottleneck hubs ranked by composite bottleneck score."""
    return get_top_bottlenecks(limit=limit)

@router.get("/delayed-corridors")
def delayed_corridors(limit: int = Query(15, ge=1, le=50)):
    """Returns corridors with the highest aggregate delay burden."""
    return get_delayed_corridors(limit=limit)

@router.get("/centrality")
def centrality():
    """Returns the stored betweenness centrality and delay metrics for each hub."""
    return get_centrality_data()
