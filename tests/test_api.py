import sys
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

# Ensure project root is on sys.path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend.main import app
from backend.api.routes.dashboard import summary, performance
from backend.api.routes.graph import get_network, get_hubs, get_corridors
from backend.api.routes.bottlenecks import top_hubs, delayed_corridors, centrality
from backend.api.routes.prediction import model_comparison, saved_test_results
from backend.ml.inference import predict_eta
from backend.api.routes.route_analysis import ftl_vs_carting
from backend.api.routes.scenarios import (
    hub_intervention,
    alternative_route,
    saved_interventions,
)
from backend.api.routes.reports import operations_report
from backend.schemas.prediction_schema import ETARequest
from backend.schemas.scenario_schema import HubInterventionRequest, AlternativeRouteRequest
from backend.ml.model_loader import ModelRegistry
from backend.services.model_service import get_models_overview
from backend.utils.config import settings


def test_root_endpoint():
    # Verify app configuration
    assert app.title == "Logistics Network Intelligence & ETA Prediction API"
    assert app.version == "2.0.0"
    paths = set(app.openapi()["paths"])
    assert {"/", "/api", "/health", "/api/health"} <= paths


def test_dashboard_summary():
    data = summary()
    assert "total_trips" in data
    assert "total_hubs" in data
    assert "total_corridors" in data
    assert data["total_trips"] == 14817
    assert data["total_hubs"] == 1590


def test_dashboard_performance():
    data = performance()
    assert isinstance(data, list)
    assert data
    assert "hour" in data[0]
    assert "Carting_delay_ratio" in data[0]
    assert data == sorted(data, key=lambda row: row["hour"])


def test_bottlenecks_top_hubs():
    hubs = top_hubs(limit=5)
    assert isinstance(hubs, list)
    assert len(hubs) <= 5
    assert hubs[0]["bottleneck_score"] >= hubs[1]["bottleneck_score"]
    assert any(h["hub_id"] == "IND712311AAA" for h in hubs)


def test_bottlenecks_delayed_corridors():
    corridors = delayed_corridors(limit=5)
    assert isinstance(corridors, list)
    assert len(corridors) <= 5
    assert "delay_burden" in corridors[0]


def test_bottlenecks_centrality():
    data = centrality()
    assert isinstance(data, list)
    assert len(data) > 0
    assert "betweenness" in data[0]


def test_graph_network():
    res = get_network(limit=20)
    assert res.total_nodes > 0
    assert len(res.html_content) > 100


def test_model_comparison_metrics():
    metrics = model_comparison()
    assert isinstance(metrics, list)
    model_names = [m["Model"] for m in metrics]
    assert "XGBoost baseline" in model_names
    assert "Fusion (final)" in model_names
    best = next(m for m in metrics if m["Model"] == "Fusion (final)")
    assert best["MAE"] == 49.3612
    assert best["R2"] == 0.958


def test_saved_test_predictions():
    predictions = saved_test_results(limit=2)
    assert len(predictions) == 2
    assert predictions[0]["trip_uuid"] == "trip-153800653897073708"
    assert predictions[0]["eta_pred"] == pytest.approx(94.008972)


def test_eta_prediction_rejects_missing_trained_model():
    req = ETARequest(
        source_center="IND000000ACB",
        destination_center="IND562132AAA",
        trip_osrm_time=180.0,
        trip_osrm_distance=250.0,
        route_type="Carting",
        hour=11,
        dayofweek=2,
        month=9,
        n_legs=2,
        n_segments=4,
        model="xgboost"
    )
    registry = SimpleNamespace(xgboost=SimpleNamespace(is_loaded=False))
    with pytest.raises(HTTPException) as exc_info:
        predict_eta(req, registry)
    assert exc_info.value.status_code == 503
    assert "missing or could not be loaded" in exc_info.value.detail
    # Zero data leakage check: input does not have actual time
    assert not hasattr(req, "trip_actual_time")


def test_supplied_xgboost_bundle_supports_live_inference():
    registry = ModelRegistry.get_instance()
    assert registry.xgboost.is_loaded, registry.xgboost.load_error
    assert len(registry.cat_mappings) == 7

    import pandas as pd

    training = pd.read_pickle(settings.OUTPUTS_DIR / "train_df.pkl")
    sample = training.iloc[0]
    request = ETARequest(
        source_center=sample["source_center"],
        destination_center=sample["destination_center"],
        trip_osrm_time=float(sample["trip_osrm_time"]),
        trip_osrm_distance=float(sample["trip_osrm_distance"]),
        route_type=sample["route_type"],
        hour=int(sample["hour"]),
        dayofweek=int(sample["dayofweek"]),
        month=int(sample["month"]),
        n_legs=int(sample["n_legs"]),
        n_segments=int(sample["n_segments"]),
        src_state=sample["src_state"],
        dst_state=sample["dst_state"],
        src_city=sample["src_city"],
        dst_city=sample["dst_city"],
        model="xgboost",
    )
    result = predict_eta(request, registry)
    assert result.model_used == "XGBoost Baseline"
    assert result.predicted_eta_minutes > 0
    assert 0 <= result.delay_probability <= 1


def test_supplied_graphsage_model_supports_graph_eta_inference():
    registry = ModelRegistry.get_instance()
    assert registry.graphsage.inference_ready

    import pandas as pd

    edges = pd.read_pickle(settings.OUTPUTS_DIR / "edges.pkl")
    sample = edges.iloc[0]
    request = ETARequest(
        source_center=sample["source_center"],
        destination_center=sample["destination_center"],
        trip_osrm_time=float(sample["mean_osrm"]),
        trip_osrm_distance=float(sample["mean_dist"]),
        model="graphsage",
    )
    result = predict_eta(request, registry)

    assert result.model_used == "Graph Network Analysis (GraphSAGE)"
    assert result.predicted_eta_minutes > 0
    assert result.delay_ratio > 0
    assert result.delay_probability is None
    assert result.is_delayed is None


def test_model_overview_exposes_graph_network_analysis_for_live_eta():
    overview = get_models_overview()
    assert len(overview["models"]) == 1
    model = overview["models"][0]
    assert model["id"] == "graphsage"
    assert model["name"] == "Graph Network Analysis"
    assert model["ready_for_inference"]


def test_hub_intervention_scenario():
    req = HubInterventionRequest(
        hub_id="IND712311AAA",
        efficiency_gain_pct=20.0,
        scope="hub_processing"
    )
    with pytest.raises(HTTPException) as exc_info:
        hub_intervention(req)
    assert exc_info.value.status_code == 503


def test_saved_intervention_outputs():
    results = saved_interventions()
    assert len(results) == 12
    assert results[0]["intervention"] == "I1 Fix top-15 bottleneck centers"
    assert results[0]["minutes_saved"] == pytest.approx(33312.4)


def test_alternative_route_scenario():
    req = AlternativeRouteRequest(
        source_center="IND000000ACB",
        destination_center="IND562132AAA",
        trip_osrm_distance=2140.0,
        trip_osrm_time=1920.0,
        route_type="FTL"
    )
    with pytest.raises(HTTPException) as exc_info:
        alternative_route(req)
    assert exc_info.value.status_code == 503


def test_route_analysis_ftl_vs_carting():
    data = ftl_vs_carting()
    assert "summary" in data
    assert data["data_source"].endswith("processed_data.parquet")
    assert data["samples_are_synthetic"] is False
    assert sum(mode["trips"] for mode in data["summary"].values()) == 14817
    assert data["summary"]["Carting"]["mean_ratio"] > data["summary"]["FTL"]["mean_ratio"]
    assert data["samples"]
    assert "trip_actual_time" in data["samples"][0]


def test_operations_report():
    report = operations_report()
    assert "executive_summary" in report
    assert "suggested_interventions" in report
    assert len(report["suggested_interventions"]) == 12
    assert "top_bottlenecks" in report


if __name__ == "__main__":
    tests = [
        ("test_root_endpoint", test_root_endpoint),
        ("test_dashboard_summary", test_dashboard_summary),
        ("test_dashboard_performance", test_dashboard_performance),
        ("test_bottlenecks_top_hubs", test_bottlenecks_top_hubs),
        ("test_bottlenecks_delayed_corridors", test_bottlenecks_delayed_corridors),
        ("test_bottlenecks_centrality", test_bottlenecks_centrality),
        ("test_graph_network", test_graph_network),
        ("test_model_comparison_metrics", test_model_comparison_metrics),
        ("test_saved_test_predictions", test_saved_test_predictions),
        ("test_eta_prediction_rejects_missing_trained_model", test_eta_prediction_rejects_missing_trained_model),
        ("test_hub_intervention_scenario", test_hub_intervention_scenario),
        ("test_saved_intervention_outputs", test_saved_intervention_outputs),
        ("test_alternative_route_scenario", test_alternative_route_scenario),
        ("test_route_analysis_ftl_vs_carting", test_route_analysis_ftl_vs_carting),
        ("test_operations_report", test_operations_report),
    ]

    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS: {name}")
            passed += 1
        except Exception as e:
            print(f"FAIL: {name} -> {e}")

    print(f"\n{passed}/{len(tests)} tests passed successfully!")
