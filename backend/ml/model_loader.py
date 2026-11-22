import math
from typing import Dict, Any, Optional
from backend.utils.config import settings
from backend.utils.logging_config import logger
from backend.ml.xgboost_model import XGBoostModel
from backend.ml.node2vec_model import Node2VecModel
from backend.ml.graphsage_model import GraphSAGEModel
from backend.ml.temporal_model import TemporalModel
from backend.ml.preprocessing import load_cat_mappings
from backend.services.output_data import load_json_output

class ModelRegistry:
    _instance: Optional['ModelRegistry'] = None

    def __init__(self):
        logger.info("Initializing ModelRegistry...")
        self.cat_mappings = load_cat_mappings()
        self.xgboost = XGBoostModel()
        self.node2vec = Node2VecModel()
        self.graphsage = GraphSAGEModel()
        self.temporal = TemporalModel()
        self.dashboard_stats = self._load_dashboard_stats()
        self.network_summary = self._load_network_summary()
        self.model_metrics = self._load_model_metrics()
        logger.info("ModelRegistry initialized successfully.")

    @classmethod
    def get_instance(cls) -> 'ModelRegistry':
        if cls._instance is None:
            cls._instance = ModelRegistry()
        return cls._instance

    def _load_network_summary(self) -> Dict[str, Any]:
        summary = self.dashboard_stats.get("summary")
        if not isinstance(summary, dict):
            raise ValueError("dashboard_stats.json must contain a summary object")
        return summary

    def _load_dashboard_stats(self) -> Dict[str, Any]:
        stats = load_json_output("dashboard_stats.json")
        if not isinstance(stats, dict):
            raise ValueError("dashboard_stats.json must contain a JSON object")
        return stats

    def _load_model_metrics(self) -> list:
        saved_metrics = load_json_output("model_metrics.json")
        if not isinstance(saved_metrics, dict):
            raise ValueError("model_metrics.json must map model names to metric objects")

        metrics = []
        for model_name, values in saved_metrics.items():
            if not isinstance(values, dict):
                raise ValueError(f"Metrics for {model_name!r} must be a JSON object")
            row = {"Model": model_name}
            row.update({
                key: None if isinstance(value, float) and not math.isfinite(value) else value
                for key, value in values.items()
            })
            metrics.append(row)
        return metrics

    def get_status(self) -> Dict[str, Any]:
        return {
            "xgboost_loaded": self.xgboost.is_loaded,
            "xgboost_load_error": self.xgboost.load_error,
            "xgboost_checkpoint_available": (
                settings.OUTPUTS_DIR / "xgboost_model.joblib"
            ).is_file(),
            "xgboost_fusion_loaded": self.xgboost.fusion_loaded,
            "node2vec_loaded": self.node2vec.is_loaded,
            "graphsage_loaded": self.graphsage.is_loaded,
            "graphsage_embeddings_loaded": self.graphsage.embeddings_loaded,
            "graphsage_checkpoint_loaded": self.graphsage.checkpoint_loaded,
            "graphsage_inference_ready": self.graphsage.inference_ready,
            "temporal_loaded": self.temporal.is_loaded,
            "cat_mappings_count": len(self.cat_mappings),
            "summary_available": bool(self.network_summary),
            "model_metrics_available": bool(self.model_metrics),
            "processed_dataset_available": (
                settings.OUTPUTS_DIR / "processed_data.parquet"
            ).is_file(),
            "test_predictions_available": (
                settings.OUTPUTS_DIR / "test_predictions.parquet"
            ).is_file(),
            "eta_inference_available": self.graphsage.inference_ready
        }
