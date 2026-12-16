"""Generate PNG visualizations for Phase 1 KG, Phase 2 KG, and project functions."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.kg_io import load_graph_json
from utils.kg_viz import plot_function_architecture, plot_knowledge_graph


def main() -> None:
    phase1_json = PROJECT_ROOT / "01_kg_basics" / "sample_kg.json"
    phase1_png = PROJECT_ROOT / "01_kg_basics" / "sample_kg.png"

    phase2_json = PROJECT_ROOT / "02_extraction" / "extracted_kg.json"
    phase2_png = PROJECT_ROOT / "02_extraction" / "extracted_kg.png"

    arch_png = PROJECT_ROOT / "project_architecture.png"

    kg1 = load_graph_json(phase1_json)
    plot_knowledge_graph(
        kg1,
        output_path=phase1_png,
        title="Phase 1: Manual Knowledge Graph",
        subtitle="01_kg_basics/sample_kg.json",
        seed=42,
    )
    print(f"[Saved] {phase1_png.relative_to(PROJECT_ROOT)}")

    kg2 = load_graph_json(phase2_json)
    plot_knowledge_graph(
        kg2,
        output_path=phase2_png,
        title="Phase 2: LLM-Extracted Knowledge Graph",
        subtitle="02_extraction/extracted_kg.json",
        seed=7,
    )
    print(f"[Saved] {phase2_png.relative_to(PROJECT_ROOT)}")

    plot_function_architecture(arch_png)
    print(f"[Saved] {arch_png.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
