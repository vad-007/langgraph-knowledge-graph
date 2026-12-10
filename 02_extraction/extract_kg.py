"""Phase 2: Automated Knowledge Graph extraction from unstructured text.

Pipeline:
1. Split raw text into chunks.
2. Use Groq (open-weight LLM) + Pydantic structured output to extract typed entities & relations.
3. Use Hugging Face embeddings (all-MiniLM-L6-v2) + cosine similarity to resolve & merge aliases.
4. Store the deduplicated Knowledge Graph in NetworkX and save to JSON.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import Literal

# Allow running directly via `python 02_extraction/extract_kg.py` from project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import networkx as nx
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel, Field

from utils.env_loader import load_project_env
from utils.kg_io import save_graph_json

GROQ_MODEL = "openai/gpt-oss-20b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.82

EntityType = Literal["Person", "Organization", "Model", "Framework"]
RelationType = Literal[
    "FOUNDED",
    "DEVELOPED",
    "HOSTS",
    "RUNS_ON",
    "USES",
    "RELATED_TO",
]


class ExtractedEntity(BaseModel):
    """A single named entity extracted from text."""

    name: str = Field(description="Canonical short name of the entity as mentioned in the text.")
    entity_type: EntityType = Field(description="Semantic category of the entity.")


class ExtractedRelation(BaseModel):
    """A directed relationship triple between two extracted entities."""

    source: str = Field(description="Name of the subject entity.")
    relation: RelationType = Field(description="Uppercase relationship label.")
    target: str = Field(description="Name of the object entity.")
    evidence: str = Field(description="Short quote or phrase from the text supporting this relation.")


class ExtractedGraph(BaseModel):
    """Structured extraction output for one text chunk."""

    entities: list[ExtractedEntity]
    relations: list[ExtractedRelation]


def chunk_by_paragraphs(text: str) -> list[str]:
    """Split text into non-empty paragraph chunks."""
    return [chunk.strip() for chunk in re.split(r"\n\s*\n", text.strip()) if chunk.strip()]


def normalize_name(name: str) -> str:
    """Normalize an entity name for exact/suffix-insensitive matching."""
    cleaned = re.sub(r"\s+", " ", name.strip().lower())
    cleaned = re.sub(r"\b(inc\.?|corp\.?|llc|framework|model)\b", "", cleaned).strip()
    return re.sub(r"\s+", " ", cleaned)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class EntityResolver:
    """Resolves entity aliases using normalized text match + HF embedding similarity."""

    def __init__(self, embedder: HuggingFaceEmbeddings, threshold: float = SIMILARITY_THRESHOLD) -> None:
        self.embedder = embedder
        self.threshold = threshold
        # canonical_name -> {"entity_type": str, "embedding": list[float], "aliases": set[str]}
        self.registry: dict[str, dict] = {}

    def resolve(self, name: str, entity_type: str) -> tuple[str, str | None]:
        """Return (canonical_name, merge_reason_or_None)."""
        clean = name.strip()
        norm = normalize_name(clean)

        # 1. Exact or normalized string match within the same entity_type
        for canonical, info in self.registry.items():
            if info["entity_type"] != entity_type:
                continue
            if canonical.lower() == clean.lower() or normalize_name(canonical) == norm:
                if clean != canonical:
                    info["aliases"].add(clean)
                    return canonical, f"normalized match '{clean}' -> '{canonical}'"
                return canonical, None

        # 2. Embedding cosine similarity match within the same entity_type
        vec = self.embedder.embed_query(clean)
        best_match: str | None = None
        best_score = -1.0

        for canonical, info in self.registry.items():
            if info["entity_type"] != entity_type:
                continue
            score = cosine_similarity(vec, info["embedding"])
            if score > best_score:
                best_score = score
                best_match = canonical

        if best_match is not None and best_score >= self.threshold:
            self.registry[best_match]["aliases"].add(clean)
            return best_match, f"embedding match ({best_score:.3f}) '{clean}' -> '{best_match}'"

        # 3. Register as a new canonical entity
        self.registry[clean] = {
            "entity_type": entity_type,
            "embedding": vec,
            "aliases": {clean},
        }
        return clean, None


EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert Knowledge Graph extractor. "
            "Extract only facts explicitly stated in the text. "
            "Every relation's source and target MUST match an entity name in your entities list. "
            "Use FOUNDED only when a Person founded an Organization; use DEVELOPED when an Organization created a Model or Framework. "
            "Use concise entity names and avoid pronouns.",
        ),
        ("human", "Extract entities and relationships from this text:\n\n{chunk}"),
    ]
)


def extract_from_chunks(chunks: list[str]) -> list[ExtractedGraph]:
    """Run Groq structured extraction using constrained JSON-schema decoding."""
    llm = ChatGroq(model=GROQ_MODEL, temperature=0)
    structured_llm = llm.with_structured_output(
        ExtractedGraph,
        method="json_schema",
        strict=True,
    )
    chain = EXTRACTION_PROMPT | structured_llm

    results: list[ExtractedGraph] = []
    for idx, chunk in enumerate(chunks, start=1):
        print(f"[Chunk {idx}/{len(chunks)}] Extracting via {GROQ_MODEL}...")
        extracted: ExtractedGraph = chain.invoke({"chunk": chunk})
        print(f"  -> {len(extracted.entities)} entities, {len(extracted.relations)} relations")
        results.append(extracted)
    return results


def build_deduplicated_kg(
    extractions: list[ExtractedGraph],
    resolver: EntityResolver,
) -> tuple[nx.MultiDiGraph, int, int]:
    """Merge chunk extractions into a single NetworkX MultiDiGraph."""
    kg = nx.MultiDiGraph()
    raw_entity_mentions = 0
    raw_relation_mentions = 0

    for chunk_idx, item in enumerate(extractions, start=1):
        local_map: dict[str, str] = {}
        raw_entity_mentions += len(item.entities)

        for ent in item.entities:
            canonical, merge_reason = resolver.resolve(ent.name, ent.entity_type)
            local_map[ent.name] = canonical
            if merge_reason:
                print(f"  [Deduplicated] {merge_reason}")

            aliases = sorted(resolver.registry[canonical]["aliases"])
            kg.add_node(canonical, entity_type=ent.entity_type, aliases=aliases)

        raw_relation_mentions += len(item.relations)
        for rel in item.relations:
            src = local_map.get(rel.source, rel.source.strip())
            tgt = local_map.get(rel.target, rel.target.strip())
            if src not in kg:
                kg.add_node(src, entity_type="Unknown", aliases=[src])
            if tgt not in kg:
                kg.add_node(tgt, entity_type="Unknown", aliases=[tgt])

            kg.add_edge(
                src,
                tgt,
                key=rel.relation,
                relation=rel.relation,
                evidence=rel.evidence,
                chunk_id=chunk_idx,
            )

    return kg, raw_entity_mentions, raw_relation_mentions


def main() -> None:
    load_project_env(override=True)

    base_dir = Path(__file__).resolve().parent
    text = (base_dir / "sample_text.txt").read_text(encoding="utf-8")
    chunks = chunk_by_paragraphs(text)

    print(f"Loaded {len(chunks)} paragraph chunks from sample_text.txt")
    extractions = extract_from_chunks(chunks)

    print(f"\nInitializing Hugging Face resolver ({EMBEDDING_MODEL})...")
    embedder = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    resolver = EntityResolver(embedder=embedder, threshold=SIMILARITY_THRESHOLD)

    print("\nBuilding deduplicated Knowledge Graph...")
    kg, raw_ents, raw_rels = build_deduplicated_kg(extractions, resolver)

    print("\n" + "=" * 60)
    print(f"Raw mentions: {raw_ents} entities, {raw_rels} relations")
    print(f"Final graph : {kg.number_of_nodes()} entities, {kg.number_of_edges()} relations")
    print("=" * 60)

    print("\nEntities:")
    for node, attrs in sorted(kg.nodes(data=True)):
        print(f"  - {node} ({attrs.get('entity_type')}) | aliases={attrs.get('aliases')}")

    print("\nRelations:")
    for u, v, data in kg.edges(data=True):
        print(f"  - ({u}) -[{data['relation']}]-> ({v})  [chunk {data['chunk_id']}]")

    out_path = base_dir / "extracted_kg.json"
    save_graph_json(kg, out_path)
    print(f"\n[Saved] {out_path.relative_to(base_dir.parent)}")


if __name__ == "__main__":
    main()
