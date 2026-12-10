"""Phase 1: Knowledge Graph fundamentals with NetworkX (no LLMs yet).

Demonstrates:
1. Property graph modeling (typed nodes, labeled directed edges, attributes)
2. Enforcing a lightweight schema (entity types & relation types)
3. 1-hop neighbor inspection (outgoing and incoming)
4. Pattern-matching triple queries (a Python equivalent of Cypher MATCH)
5. Multi-hop traversal & path discovery
6. JSON persistence (save & reload)
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any

import networkx as nx

ENTITY_TYPES = {"Person", "Organization", "Model", "Framework"}
RELATION_TYPES = {"FOUNDED", "DEVELOPED", "HOSTS", "BUILT_WITH", "INSPIRED_BY", "RUNS_ON"}


def add_entity(
    graph: nx.MultiDiGraph,
    entity_id: str,
    entity_type: str,
    **properties: Any,
) -> None:
    """Add or update a typed node in the Knowledge Graph."""
    if entity_type not in ENTITY_TYPES:
        raise ValueError(f"Unsupported entity_type '{entity_type}'. Allowed: {sorted(ENTITY_TYPES)}")
    graph.add_node(entity_id, entity_type=entity_type, **properties)


def add_relation(
    graph: nx.MultiDiGraph,
    source: str,
    relation: str,
    target: str,
    **properties: Any,
) -> None:
    """Add a directed labeled edge between two existing entities."""
    if relation not in RELATION_TYPES:
        raise ValueError(f"Unsupported relation '{relation}'. Allowed: {sorted(RELATION_TYPES)}")
    if source not in graph or target not in graph:
        missing = [node for node in (source, target) if node not in graph]
        raise KeyError(f"Cannot add relation '{relation}'; missing entity node(s): {missing}")

    # Use relation as the edge key so duplicate (source, relation, target) edges merge cleanly.
    graph.add_edge(source, target, key=relation, relation=relation, **properties)


def build_sample_kg() -> nx.MultiDiGraph:
    """Construct a small Knowledge Graph of the open-source LLM & Graph ecosystem."""
    kg = nx.MultiDiGraph()

    # Organizations
    add_entity(kg, "Meta AI", "Organization", country="USA", focus="Open-weight LLMs")
    add_entity(kg, "Mistral AI", "Organization", country="France", focus="Open-weight LLMs")
    add_entity(kg, "Hugging Face", "Organization", country="USA/France", focus="AI Hub & Models")
    add_entity(kg, "LangChain Inc", "Organization", country="USA", focus="Agent Frameworks")
    add_entity(kg, "Groq", "Organization", country="USA", focus="LPU Inference")

    # People
    add_entity(kg, "Arthur Mensch", "Person", role="CEO & Co-founder")
    add_entity(kg, "Harrison Chase", "Person", role="CEO & Co-founder")
    add_entity(kg, "Jonathan Ross", "Person", role="CEO & Founder")

    # Models
    add_entity(kg, "Llama 3.1 8B", "Model", parameters="8B", open_weights=True)
    add_entity(kg, "Llama 3.3 70B", "Model", parameters="70B", open_weights=True)
    add_entity(kg, "Mixtral 8x7B", "Model", parameters="46.7B MoE", open_weights=True)
    add_entity(kg, "all-MiniLM-L6-v2", "Model", parameters="22M", task="Embeddings")

    # Frameworks
    add_entity(kg, "LangGraph", "Framework", purpose="Stateful Agent Workflows")
    add_entity(kg, "NetworkX", "Framework", purpose="In-memory Graph Analysis")
    add_entity(kg, "Sentence-Transformers", "Framework", purpose="Dense Text Embeddings")

    # Relationships (Subject -> Predicate -> Object)
    add_relation(kg, "Arthur Mensch", "FOUNDED", "Mistral AI", year=2023)
    add_relation(kg, "Harrison Chase", "FOUNDED", "LangChain Inc", year=2022)
    add_relation(kg, "Jonathan Ross", "FOUNDED", "Groq", year=2016)

    add_relation(kg, "Meta AI", "DEVELOPED", "Llama 3.1 8B")
    add_relation(kg, "Meta AI", "DEVELOPED", "Llama 3.3 70B")
    add_relation(kg, "Mistral AI", "DEVELOPED", "Mixtral 8x7B")
    add_relation(kg, "LangChain Inc", "DEVELOPED", "LangGraph")

    add_relation(kg, "Llama 3.1 8B", "RUNS_ON", "Groq")
    add_relation(kg, "Llama 3.3 70B", "RUNS_ON", "Groq")
    add_relation(kg, "Mixtral 8x7B", "RUNS_ON", "Groq")

    add_relation(kg, "Hugging Face", "HOSTS", "Llama 3.1 8B")
    add_relation(kg, "Hugging Face", "HOSTS", "Mixtral 8x7B")
    add_relation(kg, "Hugging Face", "HOSTS", "all-MiniLM-L6-v2")

    add_relation(kg, "all-MiniLM-L6-v2", "BUILT_WITH", "Sentence-Transformers")
    add_relation(kg, "LangGraph", "INSPIRED_BY", "NetworkX", note="Graph state & edge execution")

    return kg


def inspect_neighbors(graph: nx.MultiDiGraph, entity_id: str) -> None:
    """Print 1-hop outgoing and incoming relationships for an entity."""
    attrs = graph.nodes[entity_id]
    print(f"\n[Entity] {entity_id} ({attrs.get('entity_type')}) -> {attrs}")

    print("  Outgoing:")
    for _, target, data in graph.out_edges(entity_id, data=True):
        print(f"    --[{data['relation']}]--> {target}")

    print("  Incoming:")
    for source, _, data in graph.in_edges(entity_id, data=True):
        print(f"    <--[{data['relation']}]-- {source}")


def query_triples(
    graph: nx.MultiDiGraph,
    source: str | None = None,
    relation: str | None = None,
    target: str | None = None,
    target_type: str | None = None,
) -> list[tuple[str, str, str]]:
    """Pattern-match (subject, predicate, object) triples in the graph."""
    matches: list[tuple[str, str, str]] = []
    for u, v, data in graph.edges(data=True):
        if source is not None and u != source:
            continue
        if relation is not None and data.get("relation") != relation:
            continue
        if target is not None and v != target:
            continue
        if target_type is not None and graph.nodes[v].get("entity_type") != target_type:
            continue
        matches.append((u, data["relation"], v))
    return matches


def find_multi_hop_paths(
    graph: nx.MultiDiGraph,
    start_id: str,
    target_type: str,
    max_hops: int = 3,
) -> list[list[tuple[str, str, str]]]:
    """BFS over outgoing edges to find multi-hop paths ending at a given entity_type."""
    results: list[list[tuple[str, str, str]]] = []
    queue: deque[tuple[str, list[tuple[str, str, str]], set[str]]] = deque(
        [(start_id, [], {start_id})]
    )

    while queue:
        current, path, visited = queue.popleft()
        if 1 <= len(path) <= max_hops and graph.nodes[current].get("entity_type") == target_type:
            results.append(path)
        if len(path) >= max_hops:
            continue

        for _, nxt, data in graph.out_edges(current, data=True):
            if nxt in visited:
                continue
            step = (current, data["relation"], nxt)
            queue.append((nxt, [*path, step], visited | {nxt}))

    return results


def save_graph_json(graph: nx.MultiDiGraph, output_path: Path) -> None:
    """Serialize the NetworkX graph to JSON."""
    payload = nx.node_link_data(graph, edges="edges")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_graph_json(input_path: Path) -> nx.MultiDiGraph:
    """Reload a NetworkX MultiDiGraph from JSON."""
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    return nx.node_link_graph(payload, directed=True, multigraph=True, edges="edges")


def main() -> None:
    kg = build_sample_kg()
    print(f"Built Knowledge Graph: {kg.number_of_nodes()} entities, {kg.number_of_edges()} relations")

    # 1. Inspect 1-hop neighborhood of a central node
    inspect_neighbors(kg, "Llama 3.1 8B")

    # 2. Triple pattern query (equivalent to: MATCH (m)-[:RUNS_ON]->('Groq') RETURN m)
    print("\n[Query] Models that RUNS_ON Groq:")
    for triple in query_triples(kg, relation="RUNS_ON", target="Groq"):
        print(" ", triple)

    # 3. Multi-hop traversal: Person -> ... -> Organization (2+ hops? let's find Person -> Model!)
    print("\n[Multi-hop] Paths from 'Arthur Mensch' to any Model (up to 3 hops):")
    for path in find_multi_hop_paths(kg, start_id="Arthur Mensch", target_type="Model", max_hops=3):
        formatted = " -> ".join(f"{s} -[{r}]-> {o}" for s, r, o in path)
        print(" ", formatted)

    print("\n[Multi-hop] Paths from 'Harrison Chase' to any Framework (up to 3 hops):")
    for path in find_multi_hop_paths(kg, start_id="Harrison Chase", target_type="Framework", max_hops=3):
        formatted = " -> ".join(f"{s} -[{r}]-> {o}" for s, r, o in path)
        print(" ", formatted)

    # 4. Save & reload round-trip
    out_file = Path(__file__).resolve().parent / "sample_kg.json"
    save_graph_json(kg, out_file)
    reloaded = load_graph_json(out_file)
    print(
        f"\n[Persistence OK] Saved to {out_file.name} and reloaded "
        f"({reloaded.number_of_nodes()} entities, {reloaded.number_of_edges()} relations)"
    )


if __name__ == "__main__":
    main()
