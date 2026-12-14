"""Interactive Plotly chart builders for the Riau panel clustering dashboard."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.cluster.hierarchy import dendrogram

from app.map_view import CLUSTER_PALETTE
from src.clustering import compute_ward_linkage


def _theme_tokens(template: str) -> tuple[bool, str, str, str]:
    is_dark = template == "plotly_dark"
    surface = "#1c2128" if is_dark else "#f1f5f9"
    text = "#f0f2f6" if is_dark else "#0f172a"
    grid = "#30363d" if is_dark else "#cbd5e1"
    return is_dark, surface, text, grid


def _apply_chart_theme(fig: go.Figure, template: str) -> go.Figure:
    _, surface, text, grid = _theme_tokens(template)
    fig.update_layout(
        template=template,
        paper_bgcolor=surface,
        plot_bgcolor=surface,
        font=dict(color=text),
        title_font=dict(color=text),
        legend=dict(font=dict(color=text)),
    )
    fig.update_xaxes(gridcolor=grid, zerolinecolor=grid, tickfont=dict(color=text), title_font=dict(color=text))
    fig.update_yaxes(gridcolor=grid, zerolinecolor=grid, tickfont=dict(color=text), title_font=dict(color=text))
    return fig


def plot_trajectories(
    clean_df: pd.DataFrame,
    region_clusters: pd.DataFrame,
    metric: str = "kemiskinan",
    template: str = "plotly_dark",
) -> go.Figure:
    """Line chart of 2018-2025 indicator trajectories colored by cluster."""
    merged = clean_df.merge(region_clusters[["kode_bps", "cluster_id"]], on="kode_bps")
    merged["Klaster"] = merged["cluster_id"].map(lambda c: f"Klaster {int(c)}")
    color_map = {f"Klaster {cid}": col for cid, col in CLUSTER_PALETTE.items()}
    fig = px.line(
        merged,
        x="tahun",
        y=metric,
        color="Klaster",
        line_group="kabkot",
        hover_name="kabkot",
        markers=True,
        color_discrete_map=color_map,
        template=template,
        title=f"Lintasan {metric.upper()} Kabupaten/Kota Riau (2018–2025)",
    )
    fig.update_layout(height=430, margin=dict(l=20, r=20, t=50, b=20))
    return _apply_chart_theme(fig, template)


def plot_3d_scatter(
    regional_df: pd.DataFrame,
    labels: np.ndarray,
    template: str = "plotly_dark",
) -> go.Figure:
    """3D scatter of regional mean poverty, LPE, and ln(PAD)."""
    _, surface, text, grid = _theme_tokens(template)
    df = regional_df.copy()
    df["Klaster"] = [f"Klaster {int(c)}" for c in labels]
    color_map = {f"Klaster {cid}": col for cid, col in CLUSTER_PALETTE.items()}
    fig = px.scatter_3d(
        df,
        x="kemiskinan_mean",
        y="lpe_mean",
        z="ln_pad_mean",
        color="Klaster",
        text="kabkot",
        color_discrete_map=color_map,
        template=template,
        title="Posisi Wilayah pada Ruang Fitur Rata-Rata (2018–2025)",
    )
    axis_style = dict(backgroundcolor=surface, gridcolor=grid, showbackground=True, color=text)
    fig.update_layout(
        height=480,
        margin=dict(l=10, r=10, t=50, b=10),
        scene=dict(xaxis=axis_style, yaxis=axis_style, zaxis=axis_style),
    )
    return _apply_chart_theme(fig, template)


def plot_cluster_profiles(
    regional_df: pd.DataFrame,
    labels: np.ndarray,
    template: str = "plotly_dark",
) -> go.Figure:
    """Grouped bar chart summarizing regional cluster profiles (normalized z-score)."""
    df = regional_df.copy()
    cols = ["kemiskinan_mean", "lpe_mean", "ln_pad_mean"]
    for col in cols:
        std = float(df[col].std(ddof=1))
        df[col] = (df[col] - float(df[col].mean())) / (std if std > 0 else 1.0)
    df["Klaster"] = [f"Klaster {int(c)}" for c in labels]
    summary = (
        df.groupby("Klaster", as_index=False)[cols]
        .mean()
        .melt(id_vars="Klaster", var_name="Indikator", value_name="Skor Z Rata-Rata")
    )
    color_map = {f"Klaster {cid}": col for cid, col in CLUSTER_PALETTE.items()}
    fig = px.bar(
        summary,
        x="Indikator",
        y="Skor Z Rata-Rata",
        color="Klaster",
        barmode="group",
        color_discrete_map=color_map,
        template=template,
        title="Profil Relatif Klaster (Z-Score Antar-Indikator)",
    )
    fig.update_layout(height=480, margin=dict(l=20, r=20, t=50, b=20))
    return _apply_chart_theme(fig, template)


def plot_ward_dendrogram_plotly(
    scaled_matrix: np.ndarray,
    labels_text: list[str],
    template: str = "plotly_dark",
) -> go.Figure:
    """Render Ward hierarchical dendrogram in Plotly using SciPy linkage coordinates."""
    z = compute_ward_linkage(scaled_matrix)
    dend = dendrogram(z, labels=labels_text, no_plot=True)
    fig = go.Figure()
    for xs, ys in zip(dend["icoord"], dend["dcoord"]):
        fig.add_trace(
            go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#386cb0", width=2), showlegend=False)
        )
    tick_vals = [5 + 10 * i for i in range(len(dend["ivl"]))]
    fig.update_layout(
        template=template,
        title="Dendrogram Hierarchical Clustering (Ward)",
        xaxis=dict(tickmode="array", tickvals=tick_vals, ticktext=dend["ivl"], tickangle=-30),
        yaxis_title="Jarak Euclidean",
        height=380,
        margin=dict(l=20, r=20, t=50, b=60),
    )
    return _apply_chart_theme(fig, template)


def plot_transition_heatmap(
    migration_matrix: pd.DataFrame,
    template: str = "plotly_dark",
) -> go.Figure:
    """Heatmap of annual cluster membership (12 kab/kota x 8 years)."""
    fig = px.imshow(
        migration_matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="YlGnBu",
        template=template,
        title="Matriks Status Klaster Tahunan (2018–2025)",
    )
    fig.update_layout(height=440, margin=dict(l=20, r=20, t=50, b=20))
    return _apply_chart_theme(fig, template)


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


def plot_sankey_periods(
    sankey_df: pd.DataFrame,
    template: str = "plotly_dark",
) -> go.Figure:
    """Sankey diagram of cluster migration across key pandemic & recovery milestones."""
    is_dark, surface, text, _ = _theme_tokens(template)
    node_meta: dict[str, tuple[int, int]] = {}
    node_counts: dict[str, int] = {}

    for _, row in sankey_df.iterrows():
        src, tgt = str(row["source"]), str(row["target"])
        node_meta[src] = (int(row["source_year"]), int(row["source_status"]))
        node_meta[tgt] = (int(row["target_year"]), int(row["target_status"]))
        node_counts[src] = node_counts.get(src, 0) + int(row["count"])

    for _, row in sankey_df.iterrows():
        tgt = str(row["target"])
        if tgt not in sankey_df["source"].values:
            node_counts[tgt] = node_counts.get(tgt, 0) + int(row["count"])

    nodes = sorted(node_meta.keys(), key=lambda name: node_meta[name])
    node_idx = {name: i for i, name in enumerate(nodes)}
    unique_years = sorted({yr for yr, _ in node_meta.values()})
    x_positions = {
        yr: 0.01 + 0.98 * (i / max(1, len(unique_years) - 1))
        for i, yr in enumerate(unique_years)
    }

    node_labels = [f"{name} ({node_counts.get(name, 0)} wil.)" for name in nodes]
    node_colors = [CLUSTER_PALETTE.get(node_meta[name][1], "#666666") for name in nodes]
    node_x = [x_positions[node_meta[name][0]] for name in nodes]

    link_colors: list[str] = []
    for _, row in sankey_df.iterrows():
        s_stat, t_stat = int(row["source_status"]), int(row["target_status"])
        if t_stat < s_stat:
            link_colors.append("rgba(27, 158, 119, 0.50)")
        elif t_stat > s_stat:
            link_colors.append("rgba(217, 95, 2, 0.58)")
        else:
            base = CLUSTER_PALETTE.get(s_stat, "#888888")
            link_colors.append(_hex_to_rgba(base, 0.24 if is_dark else 0.30))

    fig = go.Figure(
        go.Sankey(
            arrangement="snap",
            node=dict(
                label=node_labels,
                color=node_colors,
                x=node_x,
                pad=22,
                thickness=18,
                line=dict(
                    color="rgba(255,255,255,0.4)" if is_dark else "rgba(0,0,0,0.25)",
                    width=0.8,
                ),
            ),
            link=dict(
                source=[node_idx[s] for s in sankey_df["source"]],
                target=[node_idx[t] for t in sankey_df["target"]],
                value=sankey_df["count"].tolist(),
                color=link_colors,
                customdata=sankey_df["regions"].tolist(),
                hovertemplate=(
                    "%{source.label} → %{target.label}<br>"
                    "Jumlah: <b>%{value} wilayah</b><br>"
                    "Daerah: %{customdata}<extra></extra>"
                ),
            ),
        )
    )
    fig.update_layout(
        template=template,
        paper_bgcolor=surface,
        plot_bgcolor=surface,
        title=(
            "Alur Migrasi Status Klaster (2019 Pra-Pandemi → 2020 Syok → 2022 Pemulihan → 2025)"
            "<br><sup>Hijau = naik ke status kemiskinan lebih rendah | Oranye = turun sementara saat syok | Arahkan kursor untuk nama daerah</sup>"
        ),
        font=dict(size=12, color=text),
        title_font=dict(color=text),
        height=460,
        margin=dict(l=20, r=20, t=70, b=20),
    )
    return fig


def plot_model_comparison(
    summary_df: pd.DataFrame,
    metric: str = "silhouette",
    template: str = "plotly_dark",
) -> go.Figure:
    """Bar chart comparing clustering algorithms across k values."""
    fig = px.bar(
        summary_df,
        x="k",
        y=metric,
        color="algorithm",
        barmode="group",
        template=template,
        title=f"Perbandingan {metric.replace('_', ' ').title()} Across k=2..4",
    )
    fig.update_layout(height=380, margin=dict(l=20, r=20, t=50, b=20))
    return _apply_chart_theme(fig, template)
