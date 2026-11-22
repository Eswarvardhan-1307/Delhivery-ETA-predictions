import os
import pickle
from pathlib import Path
from typing import Optional, Dict
import numpy as np
import pandas as pd
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
from backend.utils.config import settings
from backend.utils.logging_config import logger


class _SAGELayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.self_l = nn.Linear(input_dim, output_dim)
        self.nei_l = nn.Linear(input_dim, output_dim, bias=False)

    def forward(self, features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        return self.self_l(features) + self.nei_l(torch.sparse.mm(adjacency, features))


class _GraphSAGE(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = _SAGELayer(7, 64)
        self.l2 = _SAGELayer(64, 64)
        self.drop = 0.2
        self.head = nn.Sequential(
            nn.Linear(195, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def encode(self, features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(self.l1(features, adjacency))
        hidden = F.dropout(hidden, self.drop, self.training)
        return self.l2(hidden, adjacency)

    def forward(
        self,
        features: torch.Tensor,
        adjacency: torch.Tensor,
        source_indices: torch.Tensor,
        destination_indices: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:
        embeddings = self.encode(features, adjacency)
        source = embeddings[source_indices]
        destination = embeddings[destination_indices]
        combined = torch.cat(
            [source, destination, source * destination, edge_features], dim=1
        )
        return self.head(combined).squeeze(1)


class GraphSAGEModel:
    def __init__(self, emb_path: Optional[Path] = None):
        embedding_candidates = (
            settings.OUTPUTS_DIR / "sage_emb.pkl",
            settings.OUTPUTS_DIR / "graphsage" / "sage_emb.pkl",
        )
        checkpoint_candidates = (
            settings.OUTPUTS_DIR / "graphsage_model.pth",
            settings.OUTPUTS_DIR / "graphsage" / "graphsage_model.pth",
        )
        self.emb_path = emb_path or next(
            (path for path in embedding_candidates if path.is_file()),
            embedding_candidates[0],
        )
        self.checkpoint_path = next(
            (path for path in checkpoint_candidates if path.is_file()),
            checkpoint_candidates[0],
        )
        self.embeddings: Optional[pd.DataFrame] = None
        self.weights = None
        self.embeddings_loaded = False
        self.checkpoint_loaded = False
        self.graph_data_loaded = False
        self.inference_ready = False
        self.is_loaded = False
        self.model = None
        self.nodes = []
        self.node_indices = {}
        self.features = None
        self.adjacency = None
        self.edge_feature_mean = None
        self.edge_feature_std = None
        self.edges = None
        self._load_embeddings()
        self._load_checkpoint()
        self._load_graph_data()
        self._initialize_inference()
        self.is_loaded = self.embeddings_loaded and self.checkpoint_loaded

    def _load_embeddings(self) -> None:
        if self.emb_path.exists():
            try:
                with open(self.emb_path, "rb") as f:
                    self.embeddings = pickle.load(f)
                self.embeddings_loaded = True
                logger.info(f"Loaded GraphSAGE embeddings: {self.embeddings.shape}")
            except Exception as e:
                logger.warning(f"Could not load GraphSAGE embeddings: {e}")
                self.embeddings_loaded = False
        else:
            logger.warning(f"GraphSAGE embeddings file not found at {self.emb_path}")

    def _load_checkpoint(self) -> None:
        if not self.checkpoint_path.is_file():
            logger.warning(f"GraphSAGE checkpoint not found at {self.checkpoint_path}")
            return
        try:
            import torch

            self.weights = torch.load(
                self.checkpoint_path, map_location="cpu", weights_only=True
            )
            if not isinstance(self.weights, dict):
                raise ValueError("GraphSAGE checkpoint must contain a state dictionary")
            self.checkpoint_loaded = True
            logger.info(f"Loaded GraphSAGE checkpoint from {self.checkpoint_path}")
        except Exception as e:
            logger.warning(
                f"Could not load GraphSAGE checkpoint at {self.checkpoint_path}: {e}",
                exc_info=True,
            )

    def _load_graph_data(self) -> None:
        graph_path = settings.OUTPUTS_DIR / "graph.pkl"
        node_path = settings.OUTPUTS_DIR / "node_df.pkl"
        edge_path = settings.OUTPUTS_DIR / "edges.pkl"
        if not all(path.is_file() for path in (graph_path, node_path, edge_path)):
            logger.warning(
                "GraphSAGE inference requires graph.pkl, node_df.pkl, and edges.pkl "
                "under %s",
                settings.OUTPUTS_DIR,
            )
            return
        try:
            with open(graph_path, "rb") as stream:
                graph = pickle.load(stream)
            with open(node_path, "rb") as stream:
                node_data = pickle.load(stream)
            with open(edge_path, "rb") as stream:
                edges = pickle.load(stream)

            if not isinstance(graph, nx.DiGraph):
                raise ValueError("graph.pkl must contain the trained directed graph")
            required_node_columns = {
                "in_trips", "out_trips", "in_deg", "out_deg",
                "pagerank", "in_dist", "out_dist", "in_osrm", "out_osrm",
            }
            if not isinstance(node_data, pd.DataFrame) or not required_node_columns.issubset(node_data.columns):
                raise ValueError("node_df.pkl is missing trained GraphSAGE node features")
            required_edge_columns = {
                "source_center", "destination_center", "n_trips",
                "mean_dist", "mean_osrm",
            }
            if not isinstance(edges, pd.DataFrame) or not required_edge_columns.issubset(edges.columns):
                raise ValueError("edges.pkl is missing trained GraphSAGE edge features")

            nodes = list(graph.nodes)
            node_features = pd.DataFrame(index=nodes)
            node_features["log_in_trips"] = np.log1p(node_data.loc[nodes, "in_trips"])
            node_features["log_out_trips"] = np.log1p(node_data.loc[nodes, "out_trips"])
            node_features["log_in_deg"] = np.log1p(node_data.loc[nodes, "in_deg"])
            node_features["log_out_deg"] = np.log1p(node_data.loc[nodes, "out_deg"])
            node_features["log_pagerank"] = np.log(node_data.loc[nodes, "pagerank"])
            node_features["avg_dist"] = np.log1p(
                node_data.loc[nodes, ["in_dist", "out_dist"]].mean(axis=1).fillna(0)
            )
            node_features["avg_osrm"] = np.log1p(
                node_data.loc[nodes, ["in_osrm", "out_osrm"]].mean(axis=1).fillna(0)
            )
            normalized = (node_features - node_features.mean()) / (
                node_features.std() + 1e-9
            )
            if not np.isfinite(normalized.to_numpy()).all():
                raise ValueError("GraphSAGE node features contain non-finite values")

            node_indices = {node: index for index, node in enumerate(nodes)}
            source_indices = edges["source_center"].map(node_indices)
            destination_indices = edges["destination_center"].map(node_indices)
            if source_indices.isna().any() or destination_indices.isna().any():
                raise ValueError("GraphSAGE edge endpoints are missing from graph.pkl")
            sources = source_indices.to_numpy(dtype=np.int64)
            destinations = destination_indices.to_numpy(dtype=np.int64)
            edge_weights = np.log1p(edges["n_trips"].to_numpy(dtype=np.float64))
            edge_index = np.concatenate(
                [
                    np.stack([sources, destinations]),
                    np.stack([destinations, sources]),
                ],
                axis=1,
            )
            weights = np.concatenate([edge_weights, edge_weights])
            degree = np.bincount(
                edge_index[0], weights=weights, minlength=len(nodes)
            )
            adjacency = torch.sparse_coo_tensor(
                torch.tensor(edge_index, dtype=torch.long),
                torch.tensor(
                    weights / np.maximum(degree[edge_index[0]], 1e-9),
                    dtype=torch.float32,
                ),
                (len(nodes), len(nodes)),
                check_invariants=True,
            ).coalesce()

            edge_values = np.log1p(
                edges[["n_trips", "mean_dist", "mean_osrm"]].to_numpy(dtype=np.float64)
            )
            edge_mean = edge_values.mean(axis=0)
            edge_std = edge_values.std(axis=0, ddof=1)
            if not np.isfinite(edge_values).all() or (edge_std <= 0).any():
                raise ValueError("GraphSAGE edge features cannot be normalized")

            self.nodes = nodes
            self.node_indices = node_indices
            self.features = torch.tensor(normalized.to_numpy(), dtype=torch.float32)
            self.adjacency = adjacency
            self.edge_feature_mean = edge_mean
            self.edge_feature_std = edge_std
            self.edges = edges
            self.graph_data_loaded = True
        except Exception as exc:
            logger.warning("Could not prepare GraphSAGE inference inputs: %s", exc, exc_info=True)

    def _initialize_inference(self) -> None:
        if not self.checkpoint_loaded or not self.graph_data_loaded:
            return
        try:
            model = _GraphSAGE()
            model.load_state_dict(self.weights)
            model.eval()
            self.model = model
            self.inference_ready = True
        except Exception as exc:
            logger.warning("Could not initialize GraphSAGE inference: %s", exc, exc_info=True)

    def predict_delay_ratio(self, source: str, destination: str, osrm_time: float, distance: float) -> float:
        if not self.inference_ready or self.model is None:
            raise RuntimeError("The trained GraphSAGE lane model is not ready for inference.")
        if source not in self.node_indices or destination not in self.node_indices:
            raise KeyError("Source and destination must be nodes in the supplied trained graph.")

        edge = self.edges[
            (self.edges["source_center"] == source)
            & (self.edges["destination_center"] == destination)
        ]
        trip_count = float(edge["n_trips"].iloc[0]) if not edge.empty else 0.0
        raw_edge_features = np.log1p(
            np.asarray([[trip_count, distance, osrm_time]], dtype=np.float64)
        )
        normalized_edge_features = (
            raw_edge_features - self.edge_feature_mean
        ) / self.edge_feature_std
        with torch.no_grad():
            prediction = self.model(
                self.features,
                self.adjacency,
                torch.tensor([self.node_indices[source]], dtype=torch.long),
                torch.tensor([self.node_indices[destination]], dtype=torch.long),
                torch.tensor(normalized_edge_features, dtype=torch.float32),
            )
        log_ratio = float(prediction.item())
        if not np.isfinite(log_ratio):
            raise ValueError("GraphSAGE produced a non-finite delay-ratio prediction.")
        if log_ratio > np.log(np.finfo(np.float64).max):
            raise ValueError("GraphSAGE produced an out-of-range delay-ratio prediction.")
        return float(np.exp(log_ratio))

    def get_embedding(self, node_id: str, dim: int = 64) -> np.ndarray:
        if self.embeddings is None:
            raise RuntimeError("GraphSAGE embeddings are not loaded.")
        if node_id not in self.embeddings.index:
            raise KeyError(f"No GraphSAGE embedding is available for node {node_id!r}.")
        return self.embeddings.loc[node_id].values.astype(np.float32)
