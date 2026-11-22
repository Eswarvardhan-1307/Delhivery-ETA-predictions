import os
import pickle
from pathlib import Path
from typing import Optional, Dict
import numpy as np
import pandas as pd
from backend.utils.config import settings
from backend.utils.logging_config import logger

class Node2VecModel:
    def __init__(self, emb_path: Optional[Path] = None):
        candidates = (
            settings.OUTPUTS_DIR / "n2v_emb.pkl",
            settings.OUTPUTS_DIR / "node2vec" / "n2v_emb.pkl",
        )
        self.emb_path = emb_path or next(
            (path for path in candidates if path.is_file()), candidates[0]
        )
        self.embeddings: Optional[pd.DataFrame] = None
        self.is_loaded = False
        self._load_embeddings()

    def _load_embeddings(self) -> None:
        if self.emb_path.exists():
            try:
                with open(self.emb_path, "rb") as f:
                    self.embeddings = pickle.load(f)
                self.is_loaded = True
                logger.info(f"Loaded Node2Vec embeddings: {self.embeddings.shape}")
            except Exception as e:
                logger.warning(f"Could not load Node2Vec embeddings: {e}")
                self.is_loaded = False
        else:
            logger.warning(f"Node2Vec embeddings file not found at {self.emb_path}")

    def get_embedding(self, node_id: str, dim: int = 64) -> np.ndarray:
        if self.embeddings is None:
            raise RuntimeError("Node2Vec embeddings are not loaded.")
        if node_id not in self.embeddings.index:
            raise KeyError(f"No Node2Vec embedding is available for node {node_id!r}.")
        return self.embeddings.loc[node_id].values.astype(np.float32)
