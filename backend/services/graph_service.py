import json
import tempfile
import os
from functools import lru_cache
from typing import Dict, Any, List
from backend.utils.logging_config import logger
from backend.services.output_data import load_csv_output

@lru_cache(maxsize=1)
def load_hubs_data() -> List[Dict[str, Any]]:
    frame = load_csv_output("top_bottleneck_centers.csv")
    id_column = "hub_id" if "hub_id" in frame.columns else "Unnamed: 0"
    required = {
        id_column, "name", "throughput", "avg_delay_ratio",
        "delay_burden", "betweenness", "priority",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"top_bottleneck_centers.csv is missing columns: {sorted(missing)}")
    return [
        {
            "hub_id": str(row[id_column]),
            "name": str(row["name"]),
            "throughput": float(row["throughput"]),
            "avg_delay_ratio": float(row["avg_delay_ratio"]),
            "delay_burden": float(row["delay_burden"]),
            "betweenness": float(row["betweenness"]),
            "bottleneck_score": float(row["priority"]),
            "state": str(row["name"]).rsplit(" (", 1)[-1].rstrip(")"),
        }
        for row in frame.to_dict(orient="records")
    ]

@lru_cache(maxsize=1)
def load_corridors_data() -> List[Dict[str, Any]]:
    frame = load_csv_output("top_bottleneck_lanes.csv")
    required = {
        "source_center", "destination_center", "n_trips", "mean_delay",
        "mean_dist", "mean_ratio", "delay_burden", "src", "dst",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"top_bottleneck_lanes.csv is missing columns: {sorted(missing)}")
    return [
        {
            "source": str(row["source_center"]),
            "destination": str(row["destination_center"]),
            "src_name": str(row["src"]),
            "dst_name": str(row["dst"]),
            "n_trips": int(row["n_trips"]),
            "mean_dist": float(row["mean_dist"]),
            "mean_delay": float(row["mean_delay"]),
            "mean_ratio": float(row["mean_ratio"]),
            "delay_burden": float(row["delay_burden"]),
        }
        for row in frame.to_dict(orient="records")
    ]

def generate_network_html(limit_nodes: int = 50) -> str:
    """Generates interactive network HTML using PyVis or custom D3/SVG fallback."""
    hubs = load_hubs_data()[:limit_nodes]
    corridors = load_corridors_data()
    
    # Try using PyVis if available
    try:
        import networkx as nx
        from pyvis.network import Network

        G = nx.DiGraph()
        for h in hubs:
            G.add_node(
                h["hub_id"],
                label=h["name"].split(" (")[0],
                title=f"{h['name']}\nThroughput: {h['throughput']}\nAvg Delay Ratio: {h['avg_delay_ratio']:.2f}",
                size=min(40, max(15, h["throughput"] / 25)),
                color="#e74c3c" if h["bottleneck_score"] > 0.9 else "#3498db"
            )

        for c in corridors:
            if c["source"] in G.nodes and c["destination"] in G.nodes:
                G.add_edge(
                    c["source"],
                    c["destination"],
                    value=c["n_trips"],
                    title=f"{c['src_name']} -> {c['dst_name']}\nTrips: {c['n_trips']}\nDelay: {c['mean_delay']:.1f} min",
                    color="#e67e22" if c["mean_ratio"] > 2.0 else "#95a5a6"
                )

        net = Network(height="750px", width="100%", directed=True, bgcolor="#1a1c24", font_color="white")
        net.from_nx(G)
        net.toggle_physics(True)
        
        with tempfile.NamedTemporaryFile(mode="w+", suffix=".html", delete=False) as tmp:
            net.save_graph(tmp.name)
            tmp.seek(0)
            html = tmp.read()
        os.remove(tmp.name)
        return html
    except Exception as e:
        logger.warning(f"PyVis generation error: {e}, using rich interactive HTML canvas")
        
        # Standalone SVG/JS visualization fallback
        nodes_js = json.dumps([
            {"id": h["hub_id"], "name": h["name"].split(" (")[0], "state": h.get("state", "UNK"), "score": h["bottleneck_score"], "trips": h["throughput"]}
            for h in hubs
        ])
        edges_js = json.dumps([
            {"source": c["source"], "target": c["destination"], "trips": c["n_trips"], "delay": c["mean_delay"]}
            for c in corridors
        ])

        return f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <style>
                body {{ margin: 0; background-color: #0e1117; color: #ffffff; font-family: sans-serif; overflow: hidden; }}
                #canvas {{ width: 100%; height: 750px; display: block; }}
                .legend {{ position: absolute; top: 10px; right: 10px; background: rgba(30,35,45,0.85); padding: 12px; border-radius: 8px; font-size: 13px; }}
                .dot {{ height: 12px; width: 12px; border-radius: 50%; display: inline-block; margin-right: 6px; }}
            </style>
        </head>
        <body>
            <div class="legend">
                <div><span class="dot" style="background:#e74c3c;"></span> High Bottleneck Priority</div>
                <div><span class="dot" style="background:#3498db;"></span> Major Transit Hub</div>
                <div><span class="dot" style="background:#2ecc71;"></span> Regional Delivery Center</div>
            </div>
            <canvas id="canvas"></canvas>
            <script>
                const nodes = {nodes_js};
                const edges = {edges_js};
                const canvas = document.getElementById('canvas');
                const ctx = canvas.getContext('2d');
                canvas.width = window.innerWidth;
                canvas.height = 750;

                const cx = canvas.width / 2;
                const cy = 375;
                const R = 280;

                nodes.forEach((n, i) => {{
                    const angle = (i / nodes.length) * 2 * Math.PI;
                    n.x = cx + R * Math.cos(angle);
                    n.y = cy + R * Math.sin(angle);
                }});

                const nodeMap = {{}};
                nodes.forEach(n => nodeMap[n.id] = n);

                function draw() {{
                    ctx.clearRect(0, 0, canvas.width, canvas.height);
                    
                    // Draw edges
                    edges.forEach(e => {{
                        const s = nodeMap[e.source];
                        const t = nodeMap[e.target];
                        if (s && t) {{
                            ctx.beginPath();
                            ctx.moveTo(s.x, s.y);
                            ctx.lineTo(t.x, t.y);
                            ctx.strokeStyle = 'rgba(230, 126, 34, 0.45)';
                            ctx.lineWidth = Math.min(5, Math.max(1, e.trips / 30));
                            ctx.stroke();
                        }}
                    }});

                    // Draw nodes
                    nodes.forEach(n => {{
                        ctx.beginPath();
                        ctx.arc(n.x, n.y, Math.min(18, Math.max(8, n.trips / 60)), 0, 2 * Math.PI);
                        ctx.fillStyle = n.score > 0.9 ? '#e74c3c' : (n.score > 0.85 ? '#e67e22' : '#3498db');
                        ctx.fill();
                        ctx.strokeStyle = '#ffffff';
                        ctx.lineWidth = 1.5;
                        ctx.stroke();

                        ctx.fillStyle = '#f0f2f6';
                        ctx.font = '11px sans-serif';
                        ctx.fillText(n.name, n.x + 12, n.y + 4);
                    }});
                }}
                draw();
            </script>
        </body>
        </html>
        """
