import os
import logging
import requests
from typing import Optional, Dict, Any, List

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000/api")
logger = logging.getLogger(__name__)

class BackendClient:
    """Centralized HTTP API client for communication between Streamlit and FastAPI."""
    
    @staticmethod
    def _get(endpoint: str, params: Optional[Dict[str, Any]] = None) -> Optional[Any]:
        url = f"{BACKEND_URL}/{endpoint.lstrip('/')}"
        try:
            resp = requests.get(url, params=params, timeout=12)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.RequestException as e:
            logger.warning("Backend GET %s failed: %s", url, e)
            return None

    @staticmethod
    def _post(endpoint: str, payload: Optional[Dict[str, Any]] = None) -> Optional[Any]:
        url = f"{BACKEND_URL}/{endpoint.lstrip('/')}"
        try:
            resp = requests.post(url, json=payload, timeout=15)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.RequestException as e:
            logger.warning("Backend POST %s failed: %s", url, e)
            return None

    # --- Health ---
    @classmethod
    def check_health(cls) -> bool:
        res = cls._get("health")
        return res is not None

    # --- 1. Dashboard ---
    @classmethod
    def get_dashboard_summary(cls) -> Optional[Dict[str, Any]]:
        return cls._get("dashboard/summary")

    @classmethod
    def get_models_overview(cls) -> Optional[Dict[str, Any]]:
        return cls._get("models")

    @classmethod
    def get_dashboard_performance(cls) -> Optional[List[Dict[str, Any]]]:
        return cls._get("dashboard/performance")

    # --- 2. Logistics Graph ---
    @classmethod
    def get_network_graph(cls, limit: int = 50) -> Optional[Dict[str, Any]]:
        return cls._get("graph/network", params={"limit": limit})

    @classmethod
    def get_graph_hubs(cls, limit: int = 50) -> Optional[List[Dict[str, Any]]]:
        return cls._get("graph/hubs", params={"limit": limit})

    @classmethod
    def get_graph_corridors(cls, limit: int = 50) -> Optional[List[Dict[str, Any]]]:
        return cls._get("graph/corridors", params={"limit": limit})

    # --- 3. Bottleneck Analysis ---
    @classmethod
    def get_top_bottlenecks(cls, limit: int = 10) -> Optional[List[Dict[str, Any]]]:
        return cls._get("bottlenecks/top-hubs", params={"limit": limit})

    @classmethod
    def get_delayed_corridors(cls, limit: int = 15) -> Optional[List[Dict[str, Any]]]:
        return cls._get("bottlenecks/delayed-corridors", params={"limit": limit})

    @classmethod
    def get_centrality(cls) -> Optional[List[Dict[str, Any]]]:
        return cls._get("bottlenecks/centrality")

    # --- 4. ETA Prediction ---
    @classmethod
    def predict_eta(cls, features: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        return cls._post("prediction/eta", payload=features)

    @classmethod
    def predict_batch(cls, trips: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        return cls._post("prediction/batch", payload={"trips": trips})

    @classmethod
    def get_model_comparison(cls) -> Optional[List[Dict[str, Any]]]:
        return cls._get("prediction/model-comparison")

    @classmethod
    def get_test_predictions(cls, limit: int = 10) -> Optional[List[Dict[str, Any]]]:
        return cls._get("prediction/test-results", params={"limit": limit})

    # --- 5. Route Analysis (FTL vs Carting) ---
    @classmethod
    def get_ftl_vs_carting(cls) -> Optional[Dict[str, Any]]:
        return cls._get("routes/ftl-vs-carting")

    # --- 6. What-if Scenarios ---
    @classmethod
    def get_intervention_results(cls) -> Optional[List[Dict[str, Any]]]:
        return cls._get("scenarios/interventions")

    # --- 7. Reports ---
    @classmethod
    def get_operations_report(cls) -> Optional[Dict[str, Any]]:
        return cls._get("reports/operations")
