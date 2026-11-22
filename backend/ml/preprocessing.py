import json
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
import numpy as np
from backend.utils.config import settings
from backend.utils.logging_config import logger
from backend.schemas.prediction_schema import ETARequest

NUM_FEATS = [
    'trip_osrm_time', 'trip_osrm_distance', 'n_legs', 'n_segments', 'osrm_speed_kmph',
    'dist_per_leg', 'osrm_time_per_leg', 'segs_per_leg', 'hour', 'dayofweek', 'month',
    'is_weekend', 'same_state', 'same_city'
]

CAT_FEATS = [
    'route_type', 'source_center', 'destination_center',
    'src_state', 'dst_state', 'src_city', 'dst_city'
]

FEATS = NUM_FEATS + [c + '_enc' for c in CAT_FEATS]

def load_cat_mappings() -> Dict[str, Dict[str, int]]:
    mapping_path = settings.PROCESSED_DIR / "cat_mappings.json"
    if mapping_path.is_file():
        with open(mapping_path, "r", encoding="utf-8") as f:
            mappings = json.load(f)
        if not isinstance(mappings, dict):
            raise ValueError(f"Categorical mappings must be a JSON object: {mapping_path}")
        return mappings

    training_data_path = settings.OUTPUTS_DIR / "train_df.pkl"
    if not training_data_path.is_file():
        logger.warning(
            "Categorical mappings and encoded training data are not available "
            "under %s",
            settings.OUTPUTS_DIR,
        )
        return {}

    train_df = pd.read_pickle(training_data_path)
    mappings: Dict[str, Dict[str, int]] = {}
    for feature in CAT_FEATS:
        encoded_feature = f"{feature}_enc"
        if feature not in train_df or encoded_feature not in train_df:
            raise ValueError(
                f"{training_data_path} is missing {feature!r} or {encoded_feature!r}"
            )
        pairs = train_df[[feature, encoded_feature]].drop_duplicates()
        if pairs[feature].duplicated().any() or pairs[encoded_feature].duplicated().any():
            raise ValueError(
                f"Training data contains inconsistent categorical encodings for {feature!r}"
            )
        mappings[feature] = {
            str(category): int(encoded)
            for category, encoded in pairs.itertuples(index=False, name=None)
        }

    logger.info(
        "Reconstructed categorical mappings for %d features from %s",
        len(mappings),
        training_data_path,
    )
    return mappings

def extract_features_from_request(req: ETARequest, cat_mappings: Dict[str, Dict[str, int]]) -> pd.DataFrame:
    """
    Transforms an ETARequest into a single-row DataFrame matching the exact FEATS order.
    NEVER uses trip_actual_time or eta_minutes (no data leakage).
    """
    osrm_speed = req.trip_osrm_distance / max(req.trip_osrm_time, 1.0) * 60.0
    dist_per_leg = req.trip_osrm_distance / max(req.n_legs, 1)
    osrm_time_per_leg = req.trip_osrm_time / max(req.n_legs, 1)
    segs_per_leg = req.n_segments / max(req.n_legs, 1)
    is_weekend = int(req.dayofweek >= 5)
    
    src_state = req.src_state or "UNK"
    dst_state = req.dst_state or "UNK"
    src_city = req.src_city or "UNK"
    dst_city = req.dst_city or "UNK"
    
    same_state = int(src_state == dst_state and src_state != "UNK")
    same_city = int(src_city == dst_city and src_city != "UNK")

    row = {
        'trip_osrm_time': float(req.trip_osrm_time),
        'trip_osrm_distance': float(req.trip_osrm_distance),
        'n_legs': int(req.n_legs),
        'n_segments': int(req.n_segments),
        'osrm_speed_kmph': float(osrm_speed),
        'dist_per_leg': float(dist_per_leg),
        'osrm_time_per_leg': float(osrm_time_per_leg),
        'segs_per_leg': float(segs_per_leg),
        'hour': int(req.hour),
        'dayofweek': int(req.dayofweek),
        'month': int(req.month),
        'is_weekend': int(is_weekend),
        'same_state': int(same_state),
        'same_city': int(same_city),
    }

    # Categorical encodings
    raw_cats = {
        'route_type': req.route_type,
        'source_center': req.source_center,
        'destination_center': req.destination_center,
        'src_state': src_state,
        'dst_state': dst_state,
        'src_city': src_city,
        'dst_city': dst_city,
    }

    for c in CAT_FEATS:
        mapping = cat_mappings.get(c, {})
        val = str(raw_cats.get(c, ''))
        row[c + '_enc'] = mapping[val]

    df_feats = pd.DataFrame([row])[FEATS]
    return df_feats
