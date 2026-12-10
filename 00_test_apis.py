"""Phase 0 smoke test: verify Groq LLM and Hugging Face embedding connectivity."""

from __future__ import annotations

import os
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from utils.env_loader import load_project_env


DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"


def test_groq() -> None:
    """Send a minimal prompt to an open-source model hosted on Groq."""
    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is missing from environment.")

    llm = ChatGroq(model=DEFAULT_GROQ_MODEL, temperature=0)
    response = llm.invoke(
        "In one concise sentence, define what a Knowledge Graph triple (subject, predicate, object) is."
    )
    print(f"[Groq OK] Model: {DEFAULT_GROQ_MODEL}")
    print("Response:", response.content)


def test_huggingface() -> None:
    """Verify HF token presence and generate a test embedding vector."""
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN (or HuggingFace_API_KEY) is missing from environment.")

    print(f"[HF Token OK] Loaded HF_TOKEN (length={len(hf_token)})")

    embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector = embedder.embed_query("Knowledge graphs represent entities and relationships.")
    print(f"[HuggingFace Embeddings OK] Vector dims: {len(vector)}, sample: {vector[:4]}")


if __name__ == "__main__":
    load_project_env(override=True)
    ok = True
    try:
        test_groq()
    except Exception as exc:
        ok = False
        print(f"[Groq ERROR] {type(exc).__name__}: {exc}")

    print("-" * 60)
    try:
        test_huggingface()
    except Exception as exc:
        ok = False
        print(f"[HuggingFace ERROR] {type(exc).__name__}: {exc}")

    if not ok:
        raise SystemExit(1)
