from fastapi import APIRouter, Query
from backend.services.graph_service import generate_network_html, load_hubs_data, load_corridors_data
from backend.schemas.graph_schema import NetworkGraphResponse

router = APIRouter(prefix="/graph", tags=["Logistics Graph"])

@router.get("/network", response_model=NetworkGraphResponse)
def get_network(limit: int = Query(50, ge=10, le=500)):
    """Generates dynamic directed logistics network visualization HTML."""
    hubs = load_hubs_data()
    corridors = load_corridors_data()
    html_content = generate_network_html(limit_nodes=limit)
    return NetworkGraphResponse(
        total_nodes=len(hubs),
        total_edges=len(corridors),
        html_content=html_content
    )

@router.get("/hubs")
def get_hubs(limit: int = Query(50, ge=5, le=500)):
    """Returns logistics hubs with operational metrics."""
    return load_hubs_data()[:limit]

@router.get("/corridors")
def get_corridors(limit: int = Query(50, ge=5, le=500)):
    """Returns source-to-destination corridors with transit statistics."""
    return load_corridors_data()[:limit]

