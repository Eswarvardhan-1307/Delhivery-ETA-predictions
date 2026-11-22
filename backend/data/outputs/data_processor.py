import os
import re
import json
import pickle
from pathlib import Path
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
from backend.utils.config import settings
from backend.utils.logging_config import logger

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

def add_geo(d: pd.DataFrame, col: str, prefix: str) -> None:
    """Extract state and city from hub name strings like 'Hub_Name (State)'."""
    d[f'{prefix}_state'] = d[col].str.extract(r'\(([^)]+)\)')[0].fillna('UNK')
    d[f'{prefix}_city'] = d[col].str.split('_').str[0].fillna('UNK')

def save_dataframe(df: pd.DataFrame, base_name: str, out_dir: Path) -> Path:
    """Save dataframe as parquet if pyarrow is present, else as pickle and csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / f"{base_name}.parquet"
    try:
        df.to_parquet(parquet_path, index=False)
        return parquet_path
    except Exception as e:
        logger.debug(f"Parquet save failed ({e}), saving pickle and csv for {base_name}")
        pkl_path = out_dir / f"{base_name}.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(df, f)
        csv_path = out_dir / f"{base_name}.csv"
        df.to_csv(csv_path, index=False)
        return pkl_path

def load_dataframe(base_name: str, out_dir: Path) -> pd.DataFrame:
    """Load dataframe checking parquet, pickle, or csv."""
    parquet_path = out_dir / f"{base_name}.parquet"
    pkl_path = out_dir / f"{base_name}.pkl"
    csv_path = out_dir / f"{base_name}.csv"
    
    if parquet_path.exists():
        try:
            return pd.read_parquet(parquet_path)
        except Exception:
            pass
    if pkl_path.exists():
        with open(pkl_path, "rb") as f:
            return pickle.load(f)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return pd.DataFrame()

def run_pipeline(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Executes the exact preprocessing pipeline from the Jupyter Notebook:
    Rows -> Legs -> Trips + Feature Engineering
    """
    logger.info("Starting data preprocessing pipeline...")
    df = raw_df.drop_duplicates().reset_index(drop=True)

    # 1. Parse timestamps
    for c in ['trip_creation_time', 'od_start_time', 'od_end_time', 'cutoff_timestamp']:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors='coerce', format='mixed')

    df['seq'] = df.groupby('trip_uuid').cumcount()
    df['source_name'] = df['source_name'].fillna('UNKNOWN_' + df['source_center'].astype(str))
    df['destination_name'] = df['destination_name'].fillna('UNKNOWN_' + df['destination_center'].astype(str))
    df['is_cutoff'] = df['is_cutoff'].astype(int)

    # Remove physically invalid rows
    bad = (
        (df['segment_actual_time'] < 0) | (df['segment_osrm_time'] < 0) |
        (df['segment_osrm_distance'] < 0) | (df['actual_time'] <= 0) |
        (df['osrm_time'] <= 0) | (df['od_end_time'] < df['od_start_time']) |
        df[['trip_creation_time', 'od_start_time', 'od_end_time']].isna().any(axis=1)
    )
    df = df[~bad].reset_index(drop=True)
    df = df[df['route_type'].isin(['Carting', 'FTL'])].reset_index(drop=True)
    logger.info(f"Cleaned valid segment rows: {len(df):,}")

    # 2. Rows -> Legs
    leg_keys = ['trip_uuid', 'source_center', 'destination_center']
    g = df.sort_values(['trip_uuid', 'seq']).groupby(leg_keys, sort=False)

    legs = g.agg(
        data=('data', 'first'),
        route_type=('route_type', 'first'),
        route_schedule_uuid=('route_schedule_uuid', 'first'),
        trip_creation_time=('trip_creation_time', 'first'),
        source_name=('source_name', 'first'),
        destination_name=('destination_name', 'first'),
        od_start_time=('od_start_time', 'first'),
        od_end_time=('od_end_time', 'first'),
        start_scan_to_end_scan=('start_scan_to_end_scan', 'first'),
        n_segments=('seq', 'count'),
        first_seq=('seq', 'min'),
        leg_actual_time=('segment_actual_time', 'sum'),
        leg_osrm_time=('segment_osrm_time', 'sum'),
        leg_osrm_distance=('segment_osrm_distance', 'sum'),
        leg_actual_distance=('actual_distance_to_destination', 'max'),
        cum_actual_time_last=('actual_time', 'last'),
        seg_factor_mean=('segment_factor', 'mean'),
        seg_factor_max=('segment_factor', 'max'),
        seg_factor_std=('segment_factor', 'std'),
        cutoff_rate=('is_cutoff', 'mean'),
    ).reset_index()

    legs = legs.sort_values(['trip_uuid', 'first_seq']).reset_index(drop=True)
    legs['leg_idx'] = legs.groupby('trip_uuid').cumcount()
    legs['seg_factor_std'] = legs['seg_factor_std'].fillna(0)

    legs['leg_delay_min'] = legs['leg_actual_time'] - legs['leg_osrm_time']
    legs['leg_delay_ratio'] = legs['leg_actual_time'] / legs['leg_osrm_time'].clip(lower=1)
    logger.info(f"Aggregated legs: {len(legs):,}")

    # 3. Legs -> Trips
    tg = legs.groupby('trip_uuid', sort=False)
    trips = tg.agg(
        data=('data', 'first'),
        route_type=('route_type', 'first'),
        trip_creation_time=('trip_creation_time', 'first'),
        od_start_time=('od_start_time', 'min'),
        od_end_time=('od_end_time', 'max'),
        source_center=('source_center', 'first'),
        destination_center=('destination_center', 'last'),
        source_name=('source_name', 'first'),
        destination_name=('destination_name', 'last'),
        n_legs=('leg_idx', 'count'),
        n_segments=('n_segments', 'sum'),
        trip_actual_time=('leg_actual_time', 'sum'),
        trip_osrm_time=('leg_osrm_time', 'sum'),
        trip_osrm_distance=('leg_osrm_distance', 'sum'),
        trip_actual_distance=('leg_actual_distance', 'sum'),
        cutoff_rate=('cutoff_rate', 'mean'),
        mean_seg_factor=('seg_factor_mean', 'mean'),
    ).reset_index()

    add_geo(trips, 'source_name', 'src')
    add_geo(trips, 'destination_name', 'dst')

    trips['hour'] = trips['od_start_time'].dt.hour
    trips['dayofweek'] = trips['od_start_time'].dt.dayofweek
    trips['month'] = trips['od_start_time'].dt.month
    trips['is_weekend'] = (trips['dayofweek'] >= 5).astype(int)
    trips['same_state'] = (trips['src_state'] == trips['dst_state']).astype(int)
    trips['same_city'] = (trips['src_city'] == trips['dst_city']).astype(int)
    trips['osrm_speed_kmph'] = trips['trip_osrm_distance'] / trips['trip_osrm_time'].clip(lower=1) * 60
    trips['dist_per_leg'] = trips['trip_osrm_distance'] / trips['n_legs']
    trips['osrm_time_per_leg'] = trips['trip_osrm_time'] / trips['n_legs']
    trips['segs_per_leg'] = trips['n_segments'] / trips['n_legs']

    trips['eta_minutes'] = trips['trip_actual_time']
    trips['delay_minutes'] = trips['trip_actual_time'] - trips['trip_osrm_time']
    trips['delay_ratio'] = trips['trip_actual_time'] / trips['trip_osrm_time'].clip(lower=1)

    # Delay threshold = 75th percentile of training trips
    train_mask = trips['data'] == 'training'
    delay_thr = float(trips.loc[train_mask, 'delay_ratio'].quantile(0.75))
    trips['is_delayed'] = (trips['delay_ratio'] > delay_thr).astype(int)
    logger.info(f"Trips count: {len(trips):,}, Delay threshold: {delay_thr:.3f}")

    # Encode categoricals using train mappings only
    cat_mappings = {}
    train_trips = trips[train_mask].copy().reset_index(drop=True)
    test_trips = trips[~train_mask].copy().reset_index(drop=True)

    for c in CAT_FEATS:
        unique_vals = list(train_trips[c].astype(str).unique())
        mapping = {k: i for i, k in enumerate(unique_vals)}
        cat_mappings[c] = mapping
        train_trips[c + '_enc'] = train_trips[c].astype(str).map(mapping).fillna(-1).astype(int)
        test_trips[c + '_enc'] = test_trips[c].astype(str).map(mapping).fillna(-1).astype(int)
        trips[c + '_enc'] = trips[c].astype(str).map(mapping).fillna(-1).astype(int)

    metadata = {
        'num_feats': NUM_FEATS,
        'cat_feats': CAT_FEATS,
        'feats': FEATS,
        'cat_mappings': cat_mappings,
        'delay_threshold': delay_thr,
        'total_trips': len(trips),
        'train_trips': len(train_trips),
        'test_trips': len(test_trips),
    }

    # Save processed tables and mappings to the configured output directory.
    out_dir = settings.PROCESSED_DIR
    save_dataframe(legs, 'legs', out_dir)
    save_dataframe(trips, 'trips', out_dir)
    save_dataframe(train_trips, 'train_trips', out_dir)
    save_dataframe(test_trips, 'test_trips', out_dir)

    with open(out_dir / 'metadata.json', 'w') as f:
        json.dump({k: v for k, v in metadata.items() if k != 'cat_mappings'}, f, indent=2)
    with open(out_dir / 'cat_mappings.json', 'w') as f:
        json.dump(cat_mappings, f)

    return trips, legs, train_trips, test_trips, metadata
