"""Interactive NetworkX + Plotly visualization for MemoryMesh knowledge graph."""

from typing import Optional

import networkx as nx
import plotly.graph_objects as go

from memorymesh.models import MemoryRecord
from memorymesh.storage.graph_store import MemoryGraphStore

STATUS_COLORS: dict[str, str] = {
    "ACTIVE": "#10b981",
    "HISTORICAL": "#64748b",
    "MODIFIED": "#3b82f6",
    "CONTESTED": "#f59e0b",
    "REJECTED": "#ef4444",
}

EDGE_COLORS: dict[str, str] = {
    "SUPERSEDES": "#8b5cf6",
    "MODIFIES": "#3b82f6",
    "CONTRADICTS": "#ef4444",
    "COEXISTS_WITH": "#14b8a6",
    "DEPENDS_ON": "#f97316",
    "DERIVED_FROM": "#f97316",
    "REINFORCES": "#22c55e",
}


def build_memory_graph_figure(
    graph_store: MemoryGraphStore,
    memories: list[MemoryRecord],
    *,
    status_filter: Optional[set[str]] = None,
    edge_filter: Optional[set[str]] = None,
) -> go.Figure:
    """Build an interactive Plotly figure from MemoryGraphStore."""
    g = graph_store.graph
    mem_map = {m.memory_id: m for m in memories}

    selected_nodes = [
        n
        for n, data in g.nodes(data=True)
        if not status_filter or data.get("status") in status_filter
    ]
    sub = g.subgraph(selected_nodes)

    if sub.number_of_nodes() == 0:
        fig = go.Figure()
        fig.update_layout(
            title="Memory Knowledge Graph (No matching memories)",
            height=480,
            template="plotly_dark",
        )
        return fig

    pos = nx.spring_layout(sub, seed=42, k=1.4 / max(1, sub.number_of_nodes() ** 0.5))

    edge_traces: list[go.Scatter] = []
    grouped_edges: dict[str, list[tuple[str, str, str]]] = {}

    for u, v, _, data in sub.edges(keys=True, data=True):
        etype = data.get("edge_type", "UNKNOWN")
        if edge_filter and etype not in edge_filter:
            continue
        grouped_edges.setdefault(etype, []).append(
            (u, v, data.get("rationale") or etype)
        )

    for etype, items in grouped_edges.items():
        ex: list[Optional[float]] = []
        ey: list[Optional[float]] = []
        mx: list[float] = []
        my: list[float] = []
        mtext: list[str] = []
        for u, v, rat in items:
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            ex.extend([x0, x1, None])
            ey.extend([y0, y1, None])
            mx.append((x0 + x1) / 2)
            my.append((y0 + y1) / 2)
            mtext.append(f"{etype}: {u} -> {v}<br>{rat}")

        color = EDGE_COLORS.get(etype, "#94a3b8")
        edge_traces.append(
            go.Scatter(
                x=ex,
                y=ey,
                mode="lines",
                line=dict(width=2, color=color),
                name=etype,
                hoverinfo="none",
            )
        )
        edge_traces.append(
            go.Scatter(
                x=mx,
                y=my,
                mode="markers",
                marker=dict(size=6, color=color, symbol="diamond"),
                text=mtext,
                hoverinfo="text",
                showlegend=False,
            )
        )

    node_x: list[float] = []
    node_y: list[float] = []
    node_colors: list[str] = []
    node_line_colors: list[str] = []
    node_line_widths: list[int] = []
    node_sizes: list[float] = []
    node_labels: list[str] = []
    node_hover: list[str] = []

    for nid in sub.nodes():
        x, y = pos[nid]
        node_x.append(x)
        node_y.append(y)
        attrs = sub.nodes[nid]
        mem = mem_map.get(nid)
        status = attrs.get("status", "ACTIVE")
        conf = float(attrs.get("confidence", 0.7))
        stale = bool(attrs.get("is_dependent_stale", False))
        text_val = attrs.get("canonical_text", nid)
        short = text_val[:34] + ("..." if len(text_val) > 34 else "")

        node_colors.append(STATUS_COLORS.get(status, "#94a3b8"))
        node_line_colors.append("#f97316" if stale else "#0f172a")
        node_line_widths.append(4 if stale else 2)
        node_sizes.append(18 + conf * 18)
        node_labels.append(short)

        ctx = mem.context_scope if mem else attrs.get("context_scope", {})
        vfrom = mem.valid_from[:19] if mem else str(attrs.get("valid_from", ""))[:19]
        vto = mem.valid_to[:19] if mem and mem.valid_to else "Present"
        node_hover.append(
            f"<b>{nid}</b><br>"
            f"Text: {text_val}<br>"
            f"Status: <b>{status}</b> | Confidence: <b>{conf:.2f}</b><br>"
            f"Valid: {vfrom} -> {vto}<br>"
            f"Context: {ctx}<br>"
            f"Stale Dependency: {stale}"
        )

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=node_labels,
        textposition="top center",
        textfont=dict(size=10, color="#e2e8f0"),
        hovertext=node_hover,
        hoverinfo="text",
        name="Memories",
        marker=dict(
            size=node_sizes,
            color=node_colors,
            line=dict(color=node_line_colors, width=node_line_widths),
        ),
    )

    fig = go.Figure(data=[*edge_traces, node_trace])
    fig.update_layout(
        height=560,
        margin=dict(l=16, r=16, t=36, b=16),
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig
