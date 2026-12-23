"""Plotly figure builders (dark theme). Each function returns a ``go.Figure`` and takes plain data, so they are testable without Streamlit."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard import config

FONT = dict(family="Inter, Segoe UI, system-ui, sans-serif", color=config.TEXT, size=13)


def _layout(fig: go.Figure, title: str | None = None, height: int = 340, legend: bool = True) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15), x=0.0, xanchor="left") if title else None, height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=config.PANEL, font=FONT, margin=dict(l=10, r=10, t=48 if title else 16, b=10),
        showlegend=legend, legend=dict(orientation="h", y=-0.2), hoverlabel=dict(bgcolor=config.PANEL_2, font_color=config.TEXT))
    fig.update_xaxes(gridcolor=config.BORDER, zerolinecolor=config.BORDER, linecolor=config.BORDER)
    fig.update_yaxes(gridcolor=config.BORDER, zerolinecolor=config.BORDER, linecolor=config.BORDER)
    return fig


def category_distribution(counts: Mapping[str, int], title: str = "Papers by research category") -> go.Figure:
    labels, values = list(counts), list(counts.values())
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=config.PURPLE, text=values, textposition="outside",
                           hovertemplate="%{y}: %{x} papers<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_traces(cliponaxis=False)
    fig.update_xaxes(range=[0, max(values or [1]) * 1.18])
    return _layout(fig, title, height=300, legend=False)


def chunks_per_document(rows: Sequence[Mapping[str, Any]], title: str = "Chunks per paper") -> go.Figure:
    """``rows``: dicts with ``title``, ``chunks`` and ``category``."""
    cats = sorted({r["category"] for r in rows})
    palette = [config.PURPLE, config.CYAN, config.GREEN, config.AMBER, "#f472b6", "#60a5fa"]
    fig = go.Figure()
    for i, cat in enumerate(cats):
        sub = [r for r in rows if r["category"] == cat]
        fig.add_bar(name=cat, x=[r["title"][:48] for r in sub], y=[r["chunks"] for r in sub], marker_color=palette[i % len(palette)],
                    hovertemplate="%{x}<br>%{y} chunks<extra>" + cat + "</extra>")
    fig.update_xaxes(showticklabels=False)
    return _layout(fig, title, height=340)


def grouped_bars(rows: Sequence[Mapping[str, Any]], metric: str, title: str, *, digits: int = 3, yrange: tuple[float, float] | None = None,
                 label_key: str = "Configuration", color_key: str = "key", suffix: str = "") -> go.Figure:
    """One bar per configuration for a single metric. Rows with a missing value are left out (never drawn as 0)."""
    rows = [r for r in rows if r.get(metric) is not None]
    fig = go.Figure(go.Bar(
        x=[config.BENCHMARK_SHORT.get(r[color_key], r[label_key]) for r in rows], y=[r[metric] for r in rows],
        marker_color=[config.BENCHMARK_COLORS.get(r[color_key], config.PURPLE) for r in rows],
        text=[f"{r[metric]:.{digits}f}{suffix}" for r in rows], textposition="outside", cliponaxis=False,
        hovertemplate="%{x}<br>" + metric + ": %{y:." + str(digits) + "f}<extra></extra>"))
    if yrange:
        fig.update_yaxes(range=list(yrange))
    return _layout(fig, title, height=320, legend=False)


def latency_bars(rows: Sequence[Mapping[str, Any]], title: str, *, log_scale: bool = False) -> go.Figure:
    """Mean / median / P95 per row. ``rows``: dicts with ``Pool`` or ``Configuration`` plus the three ms columns."""
    label = "Pool" if rows and "Pool" in rows[0] else "Configuration"
    fig = go.Figure()
    for col, color in (("Mean (ms)", config.PURPLE), ("Median (ms)", config.CYAN), ("P95 (ms)", config.AMBER)):
        pts = [r for r in rows if r.get(col) is not None]
        fig.add_bar(name=col.replace(" (ms)", ""), x=[r[label] for r in pts], y=[r[col] for r in pts], marker_color=color,
                    hovertemplate="%{x}<br>%{y:,.0f} ms<extra>" + col + "</extra>")
    fig.update_layout(barmode="group")
    if log_scale:
        fig.update_yaxes(type="log")
    fig.update_yaxes(title_text="milliseconds")
    return _layout(fig, title, height=340)


def score_distribution(results: Mapping[str, Sequence[Any]], title: str = "Score distribution of the top results (each method on its own scale)") -> go.Figure:
    """One panel per method: scores are NOT comparable across BM25, cosine and RRF, so axes are independent."""
    names = [k for k, v in results.items() if v]
    fig = make_subplots(rows=1, cols=max(1, len(names)), subplot_titles=[f"{config.STRATEGY_LABELS.get(n, n)} ({config.SCORE_KINDS.get(n, '')})" for n in names])
    for i, n in enumerate(names, start=1):
        hits = results[n]
        fig.add_bar(x=[h.rank for h in hits], y=[h.score for h in hits], marker_color=config.SERIES_COLORS.get(n, config.PURPLE), row=1, col=i,
                    showlegend=False, hovertemplate="rank %{x}<br>score %{y:.4f}<extra></extra>")
        fig.update_xaxes(title_text="rank", dtick=1, row=1, col=i)
    fig.update_annotations(font_size=12)
    return _layout(fig, title, height=320, legend=False)


def overlap_heatmap(matrix: Mapping[tuple[str, str], Mapping[str, float]], names: Sequence[str], title: str) -> go.Figure:
    z, text = [], []
    for a in names:
        row, trow = [], []
        for b in names:
            if a == b:
                row.append(1.0)
                trow.append("")
            else:
                v = matrix.get((a, b)) or matrix.get((b, a)) or {"jaccard": 0.0, "shared": 0}
                row.append(v["jaccard"])
                trow.append(f"{int(v['shared'])} shared")
        z.append(row)
        text.append(trow)
    labels = [config.STRATEGY_LABELS.get(n, n) for n in names]
    fig = go.Figure(go.Heatmap(z=z, x=labels, y=labels, text=text, texttemplate="%{text}", zmin=0, zmax=1,
                               colorscale=[[0, config.PANEL], [1, config.PURPLE]], colorbar=dict(title="Jaccard"),
                               hovertemplate="%{y} vs %{x}<br>Jaccard %{z:.2f}<extra></extra>"))
    return _layout(fig, title, height=300, legend=False)


def rrf_contributions(hits: Sequence[Any], rrf_k: Any, title: str = "How BM25 and dense rankings build each RRF score") -> go.Figure:
    labels = [f"#{h.rank} {(h.title or h.chunk_id)[:34]}" for h in hits]
    fig = go.Figure()
    fig.add_bar(name=f"BM25 term 1/({rrf_k}+rank)", x=labels, y=[h.bm25_rrf or 0.0 for h in hits], marker_color=config.SERIES_COLORS["bm25"])
    fig.add_bar(name=f"Dense term 1/({rrf_k}+rank)", x=labels, y=[h.dense_rrf or 0.0 for h in hits], marker_color=config.SERIES_COLORS["dense"])
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="RRF score")
    fig.update_xaxes(tickangle=-30)
    return _layout(fig, title, height=360)


def rank_movement(candidates: Sequence[Any], reranked: Sequence[Any], title: str = "Rank movement: hybrid order to cross-encoder order") -> go.Figure:
    """Slope chart for the reranked top-K: left = rank in the candidate list, right = rank after reranking."""
    fig = go.Figure()
    for h in reranked:
        before, after = h.hybrid_rank, h.rank
        if before is None:
            continue
        color = config.GREEN if before > after else (config.RED if before < after else config.MUTED)
        fig.add_trace(go.Scatter(x=["Hybrid rank", "Reranked rank"], y=[before, after], mode="lines+markers", line=dict(color=color, width=2),
                                 marker=dict(size=8), showlegend=False,
                                 hovertemplate=f"{(h.title or h.chunk_id)[:60]}<br>{before} to {after}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title_text="rank (1 = best)", dtick=1 if len(candidates) <= 25 else 5)
    return _layout(fig, title, height=420, legend=False)


def metric_ci_bars(rows: Sequence[Mapping[str, Any]], title: str) -> go.Figure:
    """Horizontal bars with 95% CI whiskers. ``rows``: label, mean, lo, hi, color."""
    fig = go.Figure(go.Bar(
        y=[r["label"] for r in rows], x=[r["mean"] for r in rows], orientation="h", marker_color=[r.get("color", config.PURPLE) for r in rows],
        error_x=dict(type="data", symmetric=False, array=[(r["hi"] - r["mean"]) if r.get("hi") is not None else 0 for r in rows],
                     arrayminus=[(r["mean"] - r["lo"]) if r.get("lo") is not None else 0 for r in rows], color=config.MUTED),
        text=[f"{r['mean']:.3f}" for r in rows], textposition="inside",
        hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, title, height=max(240, 46 * len(rows) + 80), legend=False)


def paired_delta_chart(rows: Sequence[Mapping[str, Any]], title: str) -> go.Figure:
    """Paired differences with their CI. A bar that touches zero is not a demonstrated difference. ``rows``: label, diff, lo, hi."""
    fig = go.Figure()
    for r in rows:
        sig = not (r["lo"] <= 0 <= r["hi"])
        fig.add_trace(go.Scatter(x=[r["diff"]], y=[r["label"]], mode="markers", marker=dict(size=11, color=config.AMBER if sig else config.MUTED),
                                 error_x=dict(type="data", symmetric=False, array=[r["hi"] - r["diff"]], arrayminus=[r["diff"] - r["lo"]],
                                              color=config.AMBER if sig else config.MUTED), showlegend=False,
                                 hovertemplate=f"{r['label']}<br>diff {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]<extra></extra>"))
    fig.add_vline(x=0, line_color=config.TEXT, line_dash="dot")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="difference (locked minus comparison); amber = interval excludes 0")
    return _layout(fig, title, height=max(260, 50 * len(rows) + 90), legend=False)
