"""Reusable Knowledge Graph and pipeline architecture visualization helpers."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx

ENTITY_COLORS: dict[str, dict[str, str]] = {
    "Person": {"fill": "#FEF3C7", "border": "#D97706", "badge": "#F59E0B"},
    "Organization": {"fill": "#DBEAFE", "border": "#2563EB", "badge": "#3B82F6"},
    "Model": {"fill": "#D1FAE5", "border": "#059669", "badge": "#10B981"},
    "Framework": {"fill": "#EDE9FE", "border": "#7C3AED", "badge": "#8B5CF6"},
    "Unknown": {"fill": "#F1F5F9", "border": "#64748B", "badge": "#94A3B8"},
}

EDGE_COLOR = "#475569"
BG_COLOR = "#F8FAFC"
TEXT_COLOR = "#0F172A"


def _spread_positions(
    pos: dict[str, tuple[float, float]],
    rx: float = 2.05,
    ry: float = 1.15,
    iterations: int = 160,
) -> dict[str, tuple[float, float]]:
    """Push any overly close node pairs apart in fixed [0, 10] x [0, 6.5] canvas coordinates."""
    nodes = list(pos.keys())
    coords = {n: [float(pos[n][0]), float(pos[n][1])] for n in nodes}

    for _ in range(iterations):
        moved = False
        for i, u in enumerate(nodes):
            for v in nodes[i + 1 :]:
                dx = (coords[v][0] - coords[u][0]) / rx
                dy = (coords[v][1] - coords[u][1]) / ry
                dist = math.hypot(dx, dy)
                if dist < 1e-6:
                    dx, dy, dist = 0.01, 0.01, 0.014
                if dist < 1.0:
                    push = (1.0 - dist) * 0.52
                    ux, uy = (dx / dist) * push * rx, (dy / dist) * push * ry
                    coords[u][0] -= ux
                    coords[u][1] -= uy
                    coords[v][0] += ux
                    coords[v][1] += uy
                    moved = True
        if not moved:
            break

    return {n: (c[0], c[1]) for n, c in coords.items()}


def _normalize_to_box(
    pos: dict[str, tuple[float, float]],
    width: float = 10.0,
    height: float = 6.5,
) -> dict[str, tuple[float, float]]:
    """Normalize layout coordinates into a fixed [0, width] x [0, height] canvas."""
    if not pos:
        return pos
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    return {
        node: ((x - min_x) / span_x * width, (y - min_y) / span_y * height)
        for node, (x, y) in pos.items()
    }


def _compute_layout(graph: nx.MultiDiGraph, seed: int = 42) -> dict[str, tuple[float, float]]:
    """Compute a clean layout per connected component and pack components without overlap."""
    undirected = graph.to_undirected()
    components = sorted(nx.connected_components(undirected), key=len, reverse=True)
    if not components:
        return {}

    pos: dict[str, tuple[float, float]] = {}
    cursor_x = 0.0

    for idx, comp_nodes in enumerate(components):
        sub = undirected.subgraph(comp_nodes)
        n = len(comp_nodes)
        if n == 1:
            local_pos = {next(iter(comp_nodes)): (0.0, 0.0)}
        elif n <= 4 and nx.is_tree(sub):
            # Lay out small chains vertically so horizontal card widths never collide
            order = list(nx.dfs_preorder_nodes(sub))
            local_pos = {node: (0.0, (len(order) - 1 - i) * 1.4) for i, node in enumerate(order)}
        else:
            raw = nx.kamada_kawai_layout(sub, scale=max(2.5, 0.55 * n))
            local_pos = {k: (float(v[0]), float(v[1])) for k, v in raw.items()}

        xs = [p[0] for p in local_pos.values()]
        ys = [p[1] for p in local_pos.values()]
        min_x, max_x = min(xs), max(xs)
        mid_y = (min(ys) + max(ys)) / 2.0

        shift_x = cursor_x - min_x
        for node, (nx_x, nx_y) in local_pos.items():
            pos[node] = (nx_x + shift_x, nx_y - mid_y)

        width = max(max_x - min_x, 1.2)
        cursor_x += width + 2.0

    normalized = _normalize_to_box(pos, width=10.0, height=6.5)
    spread = _spread_positions(normalized, rx=2.05, ry=1.15)
    return _normalize_to_box(spread, width=10.0, height=6.5)


def plot_knowledge_graph(
    graph: nx.MultiDiGraph,
    output_path: Path,
    title: str,
    subtitle: str | None = None,
    seed: int = 42,
    highlight_nodes: set[str] | None = None,
    highlight_edges: set[tuple[str, str, str]] | None = None,
) -> Path:
    """Render a NetworkX MultiDiGraph to a styled PNG image, optionally highlighting a subgraph."""
    fig, ax = plt.subplots(figsize=(15, 9.5), dpi=200)
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    pos = _compute_layout(graph, seed=seed)
    node_list = list(graph.nodes())
    has_highlight = highlight_nodes is not None or highlight_edges is not None
    active_nodes = highlight_nodes or set()
    active_edges = highlight_edges or set()

    xs = [p[0] for p in pos.values()] or [0.0]
    ys = [p[1] for p in pos.values()] or [0.0]
    x_span = max(max(xs) - min(xs), 1.0)
    y_span = max(max(ys) - min(ys), 1.0)
    x_pad = max(x_span * 0.16, 0.65)
    y_pad = max(y_span * 0.22, 0.65)
    ax.set_xlim(min(xs) - x_pad, max(xs) + x_pad)
    ax.set_ylim(min(ys) - y_pad, max(ys) + y_pad)

    # Draw directed edges first behind node cards
    pair_counts: dict[tuple[str, str], int] = {}
    for u, v, _, data in graph.edges(keys=True, data=True):
        pair = (u, v)
        idx = pair_counts.get(pair, 0)
        pair_counts[pair] = idx + 1
        rad = 0.08 + 0.14 * idx

        x1, y1 = pos[u]
        x2, y2 = pos[v]
        rel = data.get("relation", "")
        is_active_edge = not has_highlight or (u, rel, v) in active_edges
        edge_color = "#DC2626" if (has_highlight and is_active_edge) else EDGE_COLOR
        edge_alpha = 0.95 if is_active_edge else 0.18
        edge_lw = 2.3 if (has_highlight and is_active_edge) else 1.7

        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>",
                color=edge_color,
                alpha=edge_alpha,
                lw=edge_lw,
                mutation_scale=15,
                shrinkA=26,
                shrinkB=26,
                connectionstyle=f"arc3,rad={rad}",
            ),
            zorder=3 if is_active_edge else 1,
        )

        # Edge label at curved midpoint (arc3 bends along (-dy, dx) * rad * ~0.5)
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        dx, dy = x2 - x1, y2 - y1
        lx = mx + rad * 0.55 * dy
        ly = my - rad * 0.55 * dx

        ax.text(
            lx,
            ly,
            rel,
            fontsize=7.6,
            fontweight="bold",
            color="#991B1B" if (has_highlight and is_active_edge) else "#1E293B",
            ha="center",
            va="center",
            alpha=1.0 if is_active_edge else 0.25,
            bbox=dict(
                boxstyle="round,pad=0.2",
                facecolor="#FEF2F2" if (has_highlight and is_active_edge) else "#FFFFFF",
                edgecolor="#FCA5A5" if (has_highlight and is_active_edge) else "#CBD5E1",
                alpha=0.96 if is_active_edge else 0.35,
            ),
            zorder=4 if is_active_edge else 2,
        )

    # Draw node badges centered on each node coordinate so labels never collide with vertical edges
    for node in node_list:
        x, y = pos[node]
        etype = graph.nodes[node].get("entity_type", "Unknown")
        palette = ENTITY_COLORS.get(etype, ENTITY_COLORS["Unknown"])
        is_active_node = not has_highlight or node in active_nodes

        ax.text(
            x,
            y,
            f"{node}\n({etype})",
            fontsize=8.6,
            fontweight="bold",
            color=TEXT_COLOR,
            ha="center",
            va="center",
            alpha=1.0 if is_active_node else 0.28,
            bbox=dict(
                boxstyle="round,pad=0.42",
                facecolor=palette["fill"],
                edgecolor="#DC2626" if (has_highlight and is_active_node) else palette["border"],
                linewidth=2.6 if (has_highlight and is_active_node) else 2.0,
                alpha=1.0 if is_active_node else 0.30,
            ),
            zorder=6 if is_active_node else 2,
        )

    # Legend for entity types present in the graph
    present_types = sorted({graph.nodes[n].get("entity_type", "Unknown") for n in node_list})
    legend_handles = [
        mpatches.Patch(
            facecolor=ENTITY_COLORS.get(t, ENTITY_COLORS["Unknown"])["fill"],
            edgecolor=ENTITY_COLORS.get(t, ENTITY_COLORS["Unknown"])["border"],
            linewidth=1.6,
            label=t,
        )
        for t in present_types
    ]
    ax.legend(
        handles=legend_handles,
        title="Entity Types",
        loc="upper right",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=9,
        title_fontsize=9.5,
    )

    ax.set_title(title, fontsize=15, fontweight="bold", color=TEXT_COLOR, pad=22, loc="left")
    summary = f"{graph.number_of_nodes()} entities  |  {graph.number_of_edges()} directed relations"
    full_subtitle = f"{subtitle}  —  {summary}" if subtitle else summary
    ax.text(
        0.0,
        1.01,
        full_subtitle,
        transform=ax.transAxes,
        fontsize=10,
        color="#475569",
        va="bottom",
        ha="left",
    )

    ax.axis("off")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    return output_path


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    facecolor: str,
    edgecolor: str,
) -> None:
    """Draw a rounded card box with centered title and subtitle."""
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.014",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.64,
        title,
        fontsize=9.2,
        fontweight="bold",
        color=TEXT_COLOR,
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + h * 0.28,
        subtitle,
        fontsize=7.8,
        color="#334155",
        ha="center",
        va="center",
        zorder=4,
    )


def _connect(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    label: str = "",
    color: str = "#475569",
    rad: float = 0.0,
    label_offset: tuple[float, float] = (0.0, 0.014),
) -> None:
    """Draw a labeled directed arrow between two points in axes coordinates."""
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=1.7,
            mutation_scale=13,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=2,
    )
    if label:
        mx = (start[0] + end[0]) / 2.0 + label_offset[0]
        my = (start[1] + end[1]) / 2.0 + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            fontsize=7.2,
            fontweight="bold",
            color="#334155",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.95),
            zorder=5,
        )


def _draw_polyline_arrow(
    ax: plt.Axes,
    points: list[tuple[float, float]],
    label: str = "",
    label_pos: tuple[float, float] | None = None,
    color: str = "#2563EB",
) -> None:
    """Draw a clean multi-segment routed arrow so cross-layer wires avoid crossing boxes."""
    xs = [p[0] for p in points[:-1]]
    ys = [p[1] for p in points[:-1]]
    ax.plot(xs, ys, color=color, lw=1.7, linestyle="--", alpha=0.85, zorder=2)
    ax.annotate(
        "",
        xy=points[-1],
        xytext=points[-2],
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.7, linestyle="--", mutation_scale=13),
        zorder=2,
    )
    if label and label_pos:
        ax.text(
            label_pos[0],
            label_pos[1],
            label,
            fontsize=7.2,
            fontweight="bold",
            color=color,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor=color, alpha=0.95),
            zorder=5,
        )


def plot_function_architecture(output_path: Path) -> Path:
    """Render a diagram showing how functions across Phases 0-3 and utils/ connect."""
    fig, ax = plt.subplots(figsize=(15.5, 11.2), dpi=200)
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.04,
        0.975,
        "KnowledgeGraph_LLM — Function & Pipeline Architecture",
        fontsize=15,
        fontweight="bold",
        color=TEXT_COLOR,
        va="top",
    )
    ax.text(
        0.04,
        0.946,
        "How Phase 0 (API checks), Phase 1 (Manual KG), Phase 2 (Extraction), Phase 3 (LangGraph RAG), and utils/ connect",
        fontsize=9.8,
        color="#475569",
        va="top",
    )

    # Background bands leave clean left/right gutters (0.00-0.04 and 0.96-1.00) for cross-layer routing
    bands = [
        (0.04, 0.77, 0.92, 0.15, "#EFF6FF", "#93C5FD", "Shared Utilities (utils/) & Phase 0 (00_test_apis.py)"),
        (0.04, 0.54, 0.92, 0.20, "#ECFDF5", "#6EE7B7", "Phase 1 — Manual Knowledge Graph (01_kg_basics/manual_kg.py)"),
        (0.04, 0.23, 0.92, 0.28, "#FEF3C7", "#FCD34D", "Phase 2 — Automated Extraction & Deduplication (02_extraction/extract_kg.py)"),
        (0.04, 0.03, 0.92, 0.17, "#F5F3FF", "#C4B5FD", "Phase 3 — LangGraph GraphRAG Q&A (03_graph_rag/graph_rag.py)"),
    ]
    for bx, by, bw, bh, bg, border, label in bands:
        band = mpatches.FancyBboxPatch(
            (bx, by),
            bw,
            bh,
            boxstyle="round,pad=0.008,rounding_size=0.012",
            facecolor=bg,
            edgecolor=border,
            linewidth=1.4,
            alpha=0.55,
            zorder=1,
        )
        ax.add_patch(band)
        ax.text(bx + 0.012, by + bh - 0.012, label, fontsize=9.3, fontweight="bold", color="#1E293B", va="top")

    # Row 1: Utils + Phase 0
    _draw_box(ax, 0.06, 0.79, 0.18, 0.085, "load_project_env()", "utils/env_loader.py\nLoads .env & HF_TOKEN", "#FFFFFF", "#3B82F6")
    _draw_box(ax, 0.29, 0.79, 0.18, 0.085, "test_groq()", "00_test_apis.py\nChatGroq connectivity", "#FFFFFF", "#3B82F6")
    _draw_box(ax, 0.51, 0.79, 0.20, 0.085, "test_huggingface()", "00_test_apis.py\nall-MiniLM-L6-v2 embed", "#FFFFFF", "#3B82F6")
    _draw_box(ax, 0.75, 0.79, 0.19, 0.085, "save/load_graph_json()", "utils/kg_io.py\nNetworkX JSON I/O", "#FFFFFF", "#3B82F6")

    _connect(ax, (0.24, 0.832), (0.29, 0.832), "env", label_offset=(0.0, 0.016))
    _connect(ax, (0.15, 0.79), (0.61, 0.79), "", rad=0.10)

    # Row 2: Phase 1
    _draw_box(ax, 0.06, 0.565, 0.18, 0.085, "add_entity() & add_relation()", "Schema validation\nTyped nodes & edges", "#FFFFFF", "#10B981")
    _draw_box(ax, 0.28, 0.565, 0.17, 0.085, "build_sample_kg()", "Creates MultiDiGraph\n15 nodes, 15 edges", "#FFFFFF", "#10B981")
    _draw_box(ax, 0.50, 0.62, 0.19, 0.068, "inspect_neighbors()", "1-hop in/out edges", "#FFFFFF", "#10B981")
    _draw_box(ax, 0.50, 0.548, 0.19, 0.064, "query_triples() / BFS", "Pattern & multi-hop", "#FFFFFF", "#10B981")
    _draw_box(ax, 0.74, 0.565, 0.20, 0.085, "sample_kg.json + .png", "Persisted & plotted\nvia kg_io & kg_viz", "#FFFFFF", "#059669")

    _connect(ax, (0.24, 0.608), (0.28, 0.608))
    _connect(ax, (0.45, 0.63), (0.50, 0.654))
    _connect(ax, (0.45, 0.585), (0.50, 0.58))
    _connect(ax, (0.69, 0.608), (0.74, 0.608), "save", label_offset=(0.0, 0.016))

    # Row 3: Phase 2
    _draw_box(ax, 0.06, 0.375, 0.17, 0.082, "chunk_by_paragraphs()", "Splits sample_text.txt\ninto 3 chunks", "#FFFFFF", "#D97706")
    _draw_box(ax, 0.28, 0.375, 0.20, 0.082, "extract_from_chunks()", "Groq + Pydantic\nExtractedGraph JSON", "#FFFFFF", "#D97706")
    _draw_box(ax, 0.53, 0.375, 0.20, 0.082, "build_deduplicated_kg()", "Merges entities & adds\nevidence edges", "#FFFFFF", "#D97706")
    _draw_box(ax, 0.77, 0.375, 0.17, 0.082, "extracted_kg.json + .png", "12 nodes, 11 edges\n(plotted via kg_viz)", "#FFFFFF", "#B45309")

    _draw_box(ax, 0.28, 0.25, 0.20, 0.082, "normalize_name()", "Lowercase + strip\nsuffixes (Inc, Model...)", "#FFFFFF", "#F59E0B")
    _draw_box(ax, 0.53, 0.25, 0.20, 0.082, "EntityResolver.resolve()", "Exact match OR cosine\nsimilarity >= 0.82", "#FFFFFF", "#F59E0B")
    _draw_box(ax, 0.77, 0.25, 0.17, 0.082, "cosine_similarity()", "utils/vector_utils.py\nshared vector math", "#FFFFFF", "#F59E0B")

    _connect(ax, (0.23, 0.416), (0.28, 0.416), "chunks", label_offset=(0.0, 0.016))
    _connect(ax, (0.48, 0.416), (0.53, 0.416), "triples", label_offset=(0.0, 0.016))
    _connect(ax, (0.73, 0.416), (0.77, 0.416), "save", label_offset=(0.0, 0.016))
    _connect(ax, (0.63, 0.375), (0.63, 0.332), "resolve()", label_offset=(0.042, 0.0))
    _connect(ax, (0.53, 0.291), (0.48, 0.291), "clean", label_offset=(0.0, 0.016))
    _connect(ax, (0.73, 0.291), (0.77, 0.291), "score", label_offset=(0.0, 0.016))

    # Row 4: Phase 3
    _draw_box(ax, 0.06, 0.055, 0.19, 0.085, "KnowledgeGraphIndex", "Embeds nodes & edge\nevidence (all-MiniLM)", "#FFFFFF", "#7C3AED")
    _draw_box(ax, 0.29, 0.055, 0.18, 0.085, "link_entities()", "Exact + semantic match\n(+ broaden_search)", "#FFFFFF", "#7C3AED")
    _draw_box(ax, 0.51, 0.055, 0.20, 0.085, "expand_subgraph()", "2-hop bidirectional BFS\n+ context formatting", "#FFFFFF", "#7C3AED")
    _draw_box(ax, 0.75, 0.055, 0.19, 0.085, "synthesize_answer()", "Groq grounded reply\n+ query_subgraph.png", "#FFFFFF", "#6D28D9")

    _connect(ax, (0.25, 0.098), (0.29, 0.098), "index", label_offset=(0.0, 0.016))
    _connect(ax, (0.47, 0.098), (0.51, 0.098), "seeds", label_offset=(0.0, 0.016))
    _connect(ax, (0.71, 0.098), (0.75, 0.098), "context", label_offset=(0.0, 0.016))

    # Clean routed cross-layer arrows in the gutters
    _draw_polyline_arrow(
        ax,
        [(0.06, 0.832), (0.02, 0.832), (0.02, 0.416), (0.06, 0.416)],
        label="load_project_env()",
        label_pos=(0.085, 0.515),
        color="#2563EB",
    )
    _draw_polyline_arrow(
        ax,
        [(0.02, 0.416), (0.02, 0.098), (0.06, 0.098)],
        color="#2563EB",
    )
    _connect(ax, (0.84, 0.79), (0.84, 0.65), "kg_io", color="#2563EB", label_offset=(0.032, 0.0))
    _draw_polyline_arrow(
        ax,
        [(0.94, 0.832), (0.98, 0.832), (0.98, 0.416), (0.94, 0.416)],
        label="save/load_graph_json()",
        label_pos=(0.905, 0.515),
        color="#2563EB",
    )
    _connect(ax, (0.855, 0.375), (0.855, 0.195), "", color="#7C3AED")
    _draw_polyline_arrow(
        ax,
        [(0.855, 0.375), (0.98, 0.375), (0.98, 0.098), (0.94, 0.098)],
        label="extracted_kg.json",
        label_pos=(0.905, 0.21),
        color="#7C3AED",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    return output_path
