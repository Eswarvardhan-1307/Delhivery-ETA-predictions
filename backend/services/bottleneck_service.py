from typing import List, Dict, Any
from backend.services.graph_service import load_hubs_data, load_corridors_data

def get_top_bottlenecks(limit: int = 10) -> List[Dict[str, Any]]:
    hubs = load_hubs_data()
    return sorted(hubs, key=lambda x: x.get("bottleneck_score", 0), reverse=True)[:limit]

def get_delayed_corridors(limit: int = 15) -> List[Dict[str, Any]]:
    corridors = load_corridors_data()
    return sorted(corridors, key=lambda x: x.get("delay_burden", 0), reverse=True)[:limit]

def get_centrality_data() -> List[Dict[str, Any]]:
    hubs = load_hubs_data()
    return [
        {
            "hub_id": h["hub_id"],
            "name": h["name"],
            "betweenness": h.get("betweenness", 0.0),
            "delay_ratio": h.get("avg_delay_ratio", 1.0),
            "delay_burden": h.get("delay_burden", 0.0),
            "bottleneck_score": h.get("bottleneck_score", 0.0)
        }
        for h in hubs
    ]
