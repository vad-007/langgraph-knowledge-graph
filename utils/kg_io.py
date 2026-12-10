"""Shared NetworkX Knowledge Graph serialization helpers."""

from __future__ import annotations

import json
from pathlib import Path
import networkx as nx


def save_graph_json(graph: nx.MultiDiGraph, output_path: Path) -> None:
    """Serialize a NetworkX MultiDiGraph to JSON."""
    payload = nx.node_link_data(graph, edges="edges")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_graph_json(input_path: Path) -> nx.MultiDiGraph:
    """Reload a NetworkX MultiDiGraph from JSON."""
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    return nx.node_link_graph(payload, directed=True, multigraph=True, edges="edges")
