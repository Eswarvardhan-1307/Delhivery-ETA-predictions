import os
import pickle
import json
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
from backend.utils.config import settings
from backend.utils.logging_config import logger

class TemporalModel:
    def __init__(self, model_dir: Optional[Path] = None):
        self.model_dir = model_dir or settings.ARTIFACTS_DIR / "lstm_gru"
        self.is_loaded = False
        self.metadata_available = False
        self.best_rnn = "LSTM"
        self.meta = {}
        self._load_meta()

    def _load_meta(self) -> None:
        meta_file = self.model_dir / "meta.json"
        if meta_file.exists():
            try:
                with open(meta_file, "r") as f:
                    self.meta = json.load(f)
                self.best_rnn = self.meta.get("best_rnn", "LSTM")
                self.metadata_available = True
                logger.info(f"Loaded Temporal model metadata: {self.best_rnn}")
            except Exception as e:
                logger.warning(f"Could not load temporal metadata: {e}")

    def predict_sequence(self, osrm_time: float, route_type: str, hour: int) -> Tuple[float, float]:
        raise RuntimeError("No trained temporal model inference implementation is available.")
