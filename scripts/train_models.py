import os
import sys
import json
import pickle
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.utils.config import settings
from backend.utils.logging_config import logger
from backend.data.outputs.data_loader import load_raw_dataset
from backend.data.outputs.data_processor import run_pipeline, FEATS, NUM_FEATS, CAT_FEATS, save_dataframe

def train_all(data_path: Path, artifacts_dir: Path, storage_dir: Path):
    """
    Executes the full offline training workflow matching the Jupyter Notebook.
    Saves model and processed outputs under the configured output directories.
    """
    logger.info(f"=== Starting Model Training Pipeline ===")
    logger.info(f"Data source: {data_path}")
    logger.info(f"Artifacts output: {artifacts_dir}")

    processed_dir = storage_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset
    raw_df = load_raw_dataset(data_path)
    if raw_df.empty:
        logger.error(f"Cannot proceed: {data_path} is empty or not found.")
        logger.info("Please place your delivery_data.csv in the data/ directory.")
        return

    # 2. Run data pipeline
    trips, legs, train_trips, test_trips, meta = run_pipeline(raw_df)

    # 3. Train XGBoost Baseline
    logger.info("Training XGBoost Baseline model...")
    try:
        import xgboost as xgb
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        tr, va = train_test_split(train_trips, test_size=0.15, random_state=42)

        base_params = dict(
            learning_rate=0.05, max_depth=7, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=3, tree_method='hist', random_state=42, n_jobs=-1
        )

        reg = xgb.XGBRegressor(n_estimators=1000, early_stopping_rounds=30, **base_params)
        reg.fit(
            tr[FEATS], np.log1p(tr['eta_minutes']),
            eval_set=[(va[FEATS], np.log1p(va['eta_minutes']))],
            verbose=False
        )

        clf = xgb.XGBClassifier(n_estimators=1000, early_stopping_rounds=30, eval_metric='auc', **base_params)
        clf.fit(
            tr[FEATS], tr['is_delayed'],
            eval_set=[(va[FEATS], va['is_delayed'])],
            verbose=False
        )

        xgb_dir = artifacts_dir / "xgboost"
        xgb_dir.mkdir(parents=True, exist_ok=True)
        reg.save_model(str(xgb_dir / "reg.json"))
        clf.save_model(str(xgb_dir / "clf.json"))
        logger.info(f"Saved XGBoost models to {xgb_dir}")

        # Evaluate on test set
        test_preds = np.expm1(reg.predict(test_trips[FEATS]))
        y_test = test_trips['eta_minutes'].values
        mae = float(mean_absolute_error(y_test, test_preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, test_preds)))
        r2 = float(r2_score(y_test, test_preds))
        mape = float(np.mean(np.abs(y_test - test_preds) / np.clip(y_test, 1, None)) * 100)

        logger.info(f"XGBoost Test Evaluation: MAE={mae:.2f} min | RMSE={rmse:.2f} | R2={r2:.4f}")
    except Exception as e:
        logger.warning(f"XGBoost training skipped or error: {e}")

    # 4. Construct Network Graph & Bottleneck Centralities
    logger.info("Building NetworkX graph and calculating centralities...")
    try:
        import networkx as nx

        legs_tr = legs[legs.data == 'training']
        legs_tr = legs_tr[legs_tr.source_center != legs_tr.destination_center]

        edges = legs_tr.groupby(['source_center', 'destination_center']).agg(
            n_trips=('trip_uuid', 'nunique'),
            mean_actual=('leg_actual_time', 'mean'),
            mean_osrm=('leg_osrm_time', 'mean'),
            mean_dist=('leg_osrm_distance', 'mean'),
            mean_delay=('leg_delay_min', 'mean'),
            mean_ratio=('leg_delay_ratio', 'mean')
        ).reset_index()

        edges['delay_burden'] = edges['n_trips'] * edges['mean_delay'].clip(lower=0)

        G = nx.DiGraph()
        for r in edges.itertuples(index=False):
            G.add_edge(r.source_center, r.destination_center, **r._asdict())

        bet = nx.betweenness_centrality(G, k=min(200, len(G)), seed=42)
        pr = nx.pagerank(G, weight='n_trips')

        # Node stats
        node_df = pd.DataFrame(index=list(G.nodes))
        node_df['betweenness'] = pd.Series(bet)
        node_df['pagerank'] = pd.Series(pr)
        save_dataframe(node_df, "node_df", processed_dir)
        save_dataframe(edges, "edges", processed_dir)
        logger.info(f"Graph construction complete: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    except Exception as e:
        logger.warning(f"Graph construction error: {e}")

    # 5. Node2Vec
    logger.info("Training Node2Vec walks & Word2Vec embeddings...")
    try:
        from gensim.models import Word2Vec
        n2v_dir = artifacts_dir / "node2vec"
        n2v_dir.mkdir(parents=True, exist_ok=True)
        # Random walks on G
        nodes = list(G.nodes)
        walks = []
        for _ in range(10):
            for n in nodes:
                walk = [n]
                curr = n
                for _ in range(20):
                    nbrs = list(G.successors(curr))
                    if not nbrs:
                        break
                    curr = np.random.choice(nbrs)
                    walk.append(curr)
                walks.append(walk)
        w2v = Word2Vec(walks, vector_size=64, window=5, min_count=1, workers=4, epochs=5, seed=42)
        n2v_emb = pd.DataFrame([w2v.wv[n] if n in w2v.wv else np.zeros(64) for n in nodes], index=nodes)
        with open(n2v_dir / "n2v_emb.pkl", "wb") as f:
            pickle.dump(n2v_emb, f)
        logger.info(f"Saved Node2Vec embeddings: {n2v_emb.shape}")
    except Exception as e:
        logger.warning(f"Node2Vec training error: {e}")

    logger.info("=== Training Pipeline Finished Successfully ===")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline Training Script for Logistics ETA Models")
    parser.add_argument("--data-path", type=Path, default=settings.DATA_PATH, help="Path to delivery_data.csv")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=settings.ARTIFACTS_DIR,
        help="Path for model outputs (defaults to backend/data/outputs)",
    )
    parser.add_argument(
        "--storage-dir",
        type=Path,
        default=settings.STORAGE_DIR,
        help="Path for processed outputs (defaults to backend/data/outputs)",
    )
    args = parser.parse_args()

    train_all(args.data_path, args.artifacts_dir, args.storage_dir)
