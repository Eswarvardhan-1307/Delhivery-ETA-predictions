from typing import Dict, Any, List

import pandas as pd

from backend.ml.model_loader import ModelRegistry
from backend.services.output_data import load_parquet_output

def get_dashboard_summary() -> Dict[str, Any]:
    registry = ModelRegistry.get_instance()
    saved = registry.network_summary
    trips = load_parquet_output(
        "processed_data.parquet",
        columns=("trip_actual_time", "trip_osrm_time", "delay_ratio"),
    )
    avg_actual_time = float(saved["avg_eta_minutes"])
    avg_delay_time = float(saved["avg_delay_minutes"])
    return {
        "total_trips": int(saved["total_trips"]),
        "total_hubs": int(saved["total_nodes"]),
        "total_corridors": int(saved["total_edges"]),
        "overall_performance": "Saved model outputs",
        "avg_actual_time": avg_actual_time,
        "avg_osrm_time": avg_actual_time - avg_delay_time,
        "avg_delay_ratio": float(trips["delay_ratio"].mean()),
        "sla_breach_pct": float(saved["overall_delayed_share"]) * 100,
        "data_source": "backend/data/outputs/dashboard_stats.json and processed_data.parquet",
    }

def get_dashboard_performance() -> List[Dict[str, Any]]:
    """Aggregate observed delay ratios from the supplied processed trips."""
    trips = load_parquet_output(
        "processed_data.parquet",
        columns=("hour", "route_type", "delay_ratio"),
    )
    by_hour_mode = trips.groupby(["hour", "route_type"])["delay_ratio"].mean().unstack()
    all_modes = trips.groupby("hour")["delay_ratio"].mean()

    rows = []
    for hour in sorted(by_hour_mode.index):
        carting = by_hour_mode.at[hour, "Carting"] if "Carting" in by_hour_mode else None
        ftl = by_hour_mode.at[hour, "FTL"] if "FTL" in by_hour_mode else None
        rows.append({
            "hour": int(hour),
            "Carting_delay_ratio": None if pd.isna(carting) else float(carting),
            "FTL_delay_ratio": None if pd.isna(ftl) else float(ftl),
            "all_delay_ratio": float(all_modes.at[hour]),
        })
    return rows
