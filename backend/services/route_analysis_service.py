import json
from typing import Dict, Any

from backend.services.output_data import load_parquet_output

def get_ftl_vs_carting_comparison() -> Dict[str, Any]:
    trips = load_parquet_output(
        "processed_data.parquet",
        columns=(
            "route_type", "trip_osrm_distance", "trip_osrm_time",
            "trip_actual_time", "n_legs", "delay_ratio", "is_delayed", "hour",
        ),
    )
    return {
        "summary": {
            route_type: {
                "trips": int(len(group)),
                "avg_dist_km": float(group["trip_osrm_distance"].mean()),
                "avg_legs": float(group["n_legs"].mean()),
                "avg_eta_min": float(group["trip_actual_time"].mean()),
                "avg_delay_min": float(
                    (group["trip_actual_time"] - group["trip_osrm_time"]).mean()
                ),
                "mean_ratio": float(group["delay_ratio"].mean()),
                "median_ratio": float(group["delay_ratio"].median()),
                "delayed_rate": float(group["is_delayed"].mean()),
            }
            for route_type, group in trips.groupby("route_type")
        },
        "samples": json.loads(
            trips.sample(n=min(500, len(trips)), random_state=42).to_json(orient="records")
        ),
        "data_source": "backend/data/outputs/processed_data.parquet",
        "samples_are_synthetic": False,
    }
