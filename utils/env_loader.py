"""Minimal .env loader that maps project environment variables cleanly."""

from __future__ import annotations

import os
from pathlib import Path


def load_project_env(env_path: Path | None = None, override: bool = True) -> Path:
    """Load key=value pairs from .env into os.environ (overriding stale shell vars by default)."""
    root = Path(__file__).resolve().parent.parent
    target = env_path or (root / ".env")
    if not target.exists():
        raise FileNotFoundError(f"Could not find .env file at {target}")

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            if override:
                os.environ[key] = value
            else:
                os.environ.setdefault(key, value)

    # Hugging Face libraries expect HF_TOKEN / HUGGINGFACEHUB_API_TOKEN.
    hf_key = os.environ.get("HuggingFace_API_KEY") or os.environ.get("HUGGINGFACE_API_KEY")
    if hf_key:
        if override:
            os.environ["HF_TOKEN"] = hf_key
            os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_key
        else:
            os.environ.setdefault("HF_TOKEN", hf_key)
            os.environ.setdefault("HUGGINGFACEHUB_API_TOKEN", hf_key)

    return target
