from typing import List, Dict, Any
from backend.ml.model_loader import ModelRegistry

def get_models_overview() -> Dict[str, Any]:
    """Describe the graph model used for live ETA inference."""
    registry = ModelRegistry.get_instance()
    return {
        "status": registry.get_status(),
        "models": [
            {
                "id": "graphsage",
                "name": "Graph Network Analysis",
                "type": "Inductive graph neural network",
                "role": "GraphSAGE corridor delay-ratio model",
                "embedding_dim": 64,
                "loaded": registry.graphsage.is_loaded,
                "inference_supported": registry.graphsage.inference_ready,
                "ready_for_inference": registry.graphsage.inference_ready,
            }
        ]
    }

def get_model_comparison_metrics() -> List[Dict[str, Any]]:
    """Returns model benchmark comparison metrics."""
    registry = ModelRegistry.get_instance()
    return registry.model_metrics
