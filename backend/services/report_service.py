import datetime
from typing import Dict, Any
from backend.ml.model_loader import ModelRegistry
from backend.services.bottleneck_service import get_top_bottlenecks, get_delayed_corridors
from backend.services.dashboard_service import get_dashboard_summary
from backend.services.output_data import load_text_output
from backend.services.scenario_service import get_intervention_results

def generate_operations_report() -> Dict[str, Any]:
    summary = get_dashboard_summary()
    top_hubs = get_top_bottlenecks(5)
    top_corridors = get_delayed_corridors(5)
    generated_at = datetime.datetime.now(datetime.timezone.utc)

    return {
        "report_id": "OPS-REP-" + generated_at.strftime("%Y%m%d-%H%M"),
        "generated_at": generated_at.isoformat(),
        "scope": {
            "total_trips_monitored": summary["total_trips"],
            "total_hubs_evaluated": summary["total_hubs"],
            "corridors_analyzed": summary["total_corridors"],
            "current_sla_breach_rate": f"{summary['sla_breach_pct']:.2f}%",
        },
        "executive_summary": load_text_output("ops_memo.md"),
        "top_bottlenecks": top_hubs,
        "top_corridors": top_corridors,
        "suggested_interventions": get_intervention_results(),
        "data_provenance": (
            "Attached outputs: dashboard_stats.json, top_bottleneck_centers.csv, "
            "top_bottleneck_lanes.csv, intervention_simulation.csv and ops_memo.md."
        ),
        "disclaimer": (
            "Intervention results are precomputed model outputs, not live forecasts or "
            "controlled experiments."
        ),
    }
