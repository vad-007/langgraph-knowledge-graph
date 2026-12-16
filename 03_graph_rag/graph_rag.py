"""Phase 3: GraphRAG & Agentic Q&A with LangGraph, NetworkX, Hugging Face, and Groq.

Pipeline:
1. Load the deduplicated Knowledge Graph from Phase 2 (02_extraction/extracted_kg.json).
2. Index entities and edge descriptions with Hugging Face embeddings (all-MiniLM-L6-v2).
3. Run a stateful LangGraph workflow:
   - link_entities: Match question terms & semantics to seed entities in the graph.
   - expand_subgraph: Traverse 1-2 hops (incoming + outgoing) to gather triples & evidence.
   - broaden_search (conditional fallback): Relax thresholds if no triples were found.
   - synthesize_answer: Use Groq (openai/gpt-oss-20b) to answer strictly from graph evidence.
4. Optionally highlight the retrieved subgraph on the Knowledge Graph PNG.
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path
from typing import Any, TypedDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import networkx as nx
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import END, START, StateGraph

from utils.env_loader import load_project_env
from utils.kg_io import load_graph_json
from utils.kg_viz import plot_knowledge_graph
from utils.vector_utils import cosine_similarity

GROQ_MODEL = "openai/gpt-oss-20b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_KG_PATH = PROJECT_ROOT / "02_extraction" / "extracted_kg.json"
DEFAULT_SUBGRAPH_PNG = Path(__file__).resolve().parent / "query_subgraph.png"

DEMO_QUESTIONS = [
    "Who co-founded the company that created Mixtral 8x7B?",
    "Which organization hosts the embedding model used by LangGraph?",
    "What models run on Groq Inc., and what hardware did Groq Inc. build?",
]


class GraphRAGState(TypedDict):
    """Shared state passed across LangGraph nodes."""

    question: str
    hops: int
    seed_entities: list[str]
    retrieved_triples: list[dict[str, Any]]
    context_text: str
    answer: str
    fallback_used: bool


class KnowledgeGraphIndex:
    """In-memory semantic index over KG nodes and evidence-annotated edges."""

    def __init__(self, graph: nx.MultiDiGraph, embedder: HuggingFaceEmbeddings) -> None:
        self.graph = graph
        self.embedder = embedder

        self.node_ids: list[str] = list(graph.nodes())
        node_texts = [self._format_node_text(node) for node in self.node_ids]
        self.node_vectors: dict[str, list[float]] = dict(
            zip(self.node_ids, embedder.embed_documents(node_texts))
        ) if self.node_ids else {}

        self.edge_records: list[tuple[str, str, str]] = []
        edge_texts: list[str] = []
        for u, v, data in graph.edges(data=True):
            rel = data.get("relation", "")
            evidence = data.get("evidence", "")
            self.edge_records.append((u, rel, v))
            edge_texts.append(f"{u} {rel} {v}: {evidence}")

        edge_vecs = embedder.embed_documents(edge_texts) if edge_texts else []
        self.edge_vectors: list[tuple[tuple[str, str, str], list[float]]] = list(
            zip(self.edge_records, edge_vecs)
        )

    def _format_node_text(self, node: str) -> str:
        attrs = self.graph.nodes[node]
        etype = attrs.get("entity_type", "Unknown")
        aliases = attrs.get("aliases", [])
        alias_str = f" aliases: {', '.join(aliases)}" if aliases else ""
        return f"{node} ({etype}){alias_str}"

    def link_entities(
        self,
        question: str,
        top_k: int = 3,
        min_similarity: float = 0.25,
    ) -> list[str]:
        """Match a natural-language question to seed entity IDs in the graph."""
        q_lower = question.lower()
        exact_hits: list[str] = []
        for node in self.node_ids:
            aliases = self.graph.nodes[node].get("aliases", [node])
            candidates = {node, *aliases}
            if any(term.lower() in q_lower for term in candidates if len(term) >= 3):
                exact_hits.append(node)

        q_vec = self.embedder.embed_query(question)
        scored_nodes = sorted(
            ((cosine_similarity(q_vec, vec), node) for node, vec in self.node_vectors.items()),
            reverse=True,
        )
        semantic_hits = [node for score, node in scored_nodes[:top_k] if score >= min_similarity]

        # Also pull endpoints of the single most relevant edge if semantic_hits are sparse
        edge_hits: list[str] = []
        if self.edge_vectors:
            best_edge_score, (u, _, v) = max(
                ((cosine_similarity(q_vec, vec), rec) for rec, vec in self.edge_vectors),
                key=lambda item: item[0],
            )
            if best_edge_score >= min_similarity:
                edge_hits.extend([u, v])

        ordered_unique: list[str] = []
        for node in [*exact_hits, *semantic_hits, *edge_hits]:
            if node not in ordered_unique:
                ordered_unique.append(node)
        return ordered_unique[: max(top_k, len(exact_hits))]


def expand_subgraph(
    graph: nx.MultiDiGraph,
    seeds: list[str],
    hops: int = 2,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Collect unique triples within `hops` undirected steps of the seed entities."""
    if not seeds:
        return [], set()

    visited_nodes: set[str] = {s for s in seeds if s in graph}
    queue: deque[tuple[str, int]] = deque((s, 0) for s in visited_nodes)

    while queue:
        current, depth = queue.popleft()
        if depth >= hops:
            continue
        neighbors = set(graph.successors(current)) | set(graph.predecessors(current))
        for nxt in neighbors:
            if nxt not in visited_nodes:
                visited_nodes.add(nxt)
                queue.append((nxt, depth + 1))

    triples: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for u, v, data in graph.edges(data=True):
        if u in visited_nodes and v in visited_nodes:
            rel = data.get("relation", "")
            key = (u, rel, v)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            triples.append(
                {
                    "source": u,
                    "source_type": graph.nodes[u].get("entity_type", "Unknown"),
                    "relation": rel,
                    "target": v,
                    "target_type": graph.nodes[v].get("entity_type", "Unknown"),
                    "evidence": data.get("evidence", ""),
                    "chunk_id": data.get("chunk_id"),
                }
            )

    return triples, visited_nodes


def format_subgraph_context(triples: list[dict[str, Any]]) -> str:
    """Format retrieved graph triples and evidence quotes for LLM synthesis."""
    if not triples:
        return "No matching graph triples were retrieved."
    lines: list[str] = []
    for idx, t in enumerate(triples, start=1):
        ev = f' | evidence: "{t["evidence"]}"' if t.get("evidence") else ""
        lines.append(
            f"{idx}. ({t['source']} [{t['source_type']}]) -[{t['relation']}]-> "
            f"({t['target']} [{t['target_type']}]){ev}"
        )
    return "\n".join(lines)


ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a precise Knowledge Graph Q&A assistant. "
            "Answer the user's question using ONLY the retrieved Knowledge Graph triples and evidence below. "
            "If the graph does not contain enough information, state clearly what is missing. "
            "Keep the answer concise and cite the relevant (source -[RELATION]-> target) path(s).",
        ),
        (
            "human",
            "Question: {question}\n\n"
            "Seed Entities: {seeds}\n\n"
            "Retrieved Subgraph Triples:\n{context}",
        ),
    ]
)


def build_graph_rag_app(
    graph: nx.MultiDiGraph,
    index: KnowledgeGraphIndex,
    llm: ChatGroq,
):
    """Build and compile the LangGraph GraphRAG workflow."""
    answer_chain = ANSWER_PROMPT | llm

    def link_entities_node(state: GraphRAGState) -> dict[str, Any]:
        seeds = index.link_entities(state["question"], top_k=3, min_similarity=0.25)
        return {"seed_entities": seeds}

    def expand_subgraph_node(state: GraphRAGState) -> dict[str, Any]:
        triples, _ = expand_subgraph(graph, state["seed_entities"], hops=state["hops"])
        return {
            "retrieved_triples": triples,
            "context_text": format_subgraph_context(triples),
        }

    def broaden_search_node(state: GraphRAGState) -> dict[str, Any]:
        # Lower threshold so at least the closest nodes in the KG are explored once
        seeds = index.link_entities(state["question"], top_k=3, min_similarity=-1.0)
        return {"seed_entities": seeds, "fallback_used": True}

    def synthesize_answer_node(state: GraphRAGState) -> dict[str, Any]:
        if not state["retrieved_triples"]:
            return {
                "answer": "I could not find supporting entities or relationships in the Knowledge Graph for that question."
            }
        response = answer_chain.invoke(
            {
                "question": state["question"],
                "seeds": ", ".join(state["seed_entities"]) or "None",
                "context": state["context_text"],
            }
        )
        return {"answer": str(response.content).strip()}

    def route_after_expand(state: GraphRAGState) -> str:
        if state["retrieved_triples"] or state["fallback_used"]:
            return "synthesize_answer"
        return "broaden_search"

    workflow = StateGraph(GraphRAGState)
    workflow.add_node("link_entities", link_entities_node)
    workflow.add_node("expand_subgraph", expand_subgraph_node)
    workflow.add_node("broaden_search", broaden_search_node)
    workflow.add_node("synthesize_answer", synthesize_answer_node)

    workflow.add_edge(START, "link_entities")
    workflow.add_edge("link_entities", "expand_subgraph")
    workflow.add_conditional_edges(
        "expand_subgraph",
        route_after_expand,
        {
            "synthesize_answer": "synthesize_answer",
            "broaden_search": "broaden_search",
        },
    )
    workflow.add_edge("broaden_search", "expand_subgraph")
    workflow.add_edge("synthesize_answer", END)

    return workflow.compile()


def run_query(
    app,
    graph: nx.MultiDiGraph,
    question: str,
    hops: int = 2,
    plot_path: Path | None = None,
) -> GraphRAGState:
    """Invoke the compiled LangGraph app for one question and optionally save a highlighted PNG."""
    result: GraphRAGState = app.invoke(
        {
            "question": question,
            "hops": hops,
            "seed_entities": [],
            "retrieved_triples": [],
            "context_text": "",
            "answer": "",
            "fallback_used": False,
        }
    )

    print("\n" + "=" * 72)
    print(f"Question : {result['question']}")
    print(f"Seeds    : {result['seed_entities']}")
    print(f"Triples  : {len(result['retrieved_triples'])} retrieved ({hops}-hop expansion)")
    for t in result["retrieved_triples"]:
        print(f"  - ({t['source']}) -[{t['relation']}]-> ({t['target']})")
    print(f"\nAnswer:\n{result['answer']}")

    if plot_path is not None and result["retrieved_triples"]:
        active_edges = {(t["source"], t["relation"], t["target"]) for t in result["retrieved_triples"]}
        active_nodes = {t["source"] for t in result["retrieved_triples"]} | {
            t["target"] for t in result["retrieved_triples"]
        }
        plot_knowledge_graph(
            graph,
            output_path=plot_path,
            title="Phase 3: GraphRAG Retrieved Subgraph",
            subtitle=f'Query: "{question}"',
            seed=7,
            highlight_nodes=active_nodes,
            highlight_edges=active_edges,
        )
        print(f"\n[Saved Subgraph Highlight] {plot_path.relative_to(PROJECT_ROOT)}")

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 3 LangGraph GraphRAG Q&A over extracted KG.")
    parser.add_argument("--question", type=str, default=None, help="Single question to answer.")
    parser.add_argument("--hops", type=int, default=2, help="Subgraph expansion hops (default: 2).")
    parser.add_argument("--interactive", action="store_true", help="Run interactive Q&A prompt loop.")
    parser.add_argument("--no-plot", action="store_true", help="Skip generating query_subgraph.png.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_project_env(override=True)

    kg = load_graph_json(DEFAULT_KG_PATH)
    print(
        f"Loaded Knowledge Graph: {kg.number_of_nodes()} entities, "
        f"{kg.number_of_edges()} relations ({DEFAULT_KG_PATH.relative_to(PROJECT_ROOT)})"
    )

    print(f"Indexing entities & edges with {EMBEDDING_MODEL}...")
    embedder = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    index = KnowledgeGraphIndex(graph=kg, embedder=embedder)

    llm = ChatGroq(model=GROQ_MODEL, temperature=0)
    app = build_graph_rag_app(graph=kg, index=index, llm=llm)

    plot_target = None if args.no_plot else DEFAULT_SUBGRAPH_PNG

    if args.question:
        run_query(app, kg, args.question, hops=args.hops, plot_path=plot_target)
        return

    if args.interactive:
        print("\nInteractive GraphRAG Q&A (type 'exit' or 'quit' to stop):")
        while True:
            user_q = input("\nAsk> ").strip()
            if not user_q or user_q.lower() in {"exit", "quit"}:
                break
            run_query(app, kg, user_q, hops=args.hops, plot_path=plot_target)
        return

    for idx, demo_q in enumerate(DEMO_QUESTIONS):
        run_query(
            app,
            kg,
            demo_q,
            hops=args.hops,
            plot_path=plot_target if idx == 0 else None,
        )


if __name__ == "__main__":
    main()
