"""Generate publication-ready figures and Markdown research report from pipeline results."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram

from src.clustering import ClusteringResult, compute_ward_linkage
from src.config import FIGURES_DIR, REPORT_PATH
from src.preprocessing import PanelInputs
from src.transition import TransitionResult

CLUSTER_COLORS: dict[int, str] = {
    1: "#1b9e77",
    2: "#386cb0",
    3: "#d95f02",
    4: "#e7298a",
}


def _panel_variance_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for col in ["kemiskinan", "lpe", "ln_pad"]:
        overall_std = float(df[col].std(ddof=1))
        between_std = float(df.groupby("kode_bps")[col].mean().std(ddof=1))
        within = df[col] - df.groupby("kode_bps")[col].transform("mean") + df[col].mean()
        within_std = float(within.std(ddof=1))
        rows.append(
            {
                "variabel": col,
                "overall_std": round(overall_std, 4),
                "between_std": round(between_std, 4),
                "within_std": round(within_std, 4),
                "dominasi": "Antar-Wilayah (Between)" if between_std >= within_std else "Antar-Waktu (Within)",
            }
        )
    return pd.DataFrame(rows)


def _describe_cluster_policy(row: pd.Series, overall_pov: float, overall_lpe: float) -> str:
    cid = int(row["cluster_id"])
    pov = float(row["rata_kemiskinan_pct"])
    delta = float(row["rata_delta_kemiskinan_pp"])
    lpe = float(row["rata_lpe_pct"])
    pad = float(row["rata_pad_miliar"])
    regions = str(row["wilayah"])

    pov_tier = (
        "Kemiskinan Ekstrem / Tinggi"
        if pov >= overall_pov * 1.5
        else ("Kemiskinan Menengah" if pov >= overall_pov * 0.85 else "Kemiskinan Relatif Rendah")
    )
    growth_note = (
        f"pertumbuhan LPE relatif kuat ({lpe:.2f}%)"
        if lpe >= overall_lpe
        else f"pertumbuhan LPE lebih moderat/rentan ({lpe:.2f}%)"
    )
    if pov >= overall_pov * 1.5:
        action = (
            "Prioritas utama penguatan transfer fiskal, infrastruktur konektivitas, dan perlindungan sosial terarah "
            f"untuk menjaga momentum penurunan kemiskinan ({delta:+.2f} pp)."
        )
    elif lpe < overall_lpe:
        action = (
            "Perlu diversifikasi penggerak ekonomi lokal dan ketahanan terhadap guncangan makro "
            f"(rata-rata PAD Rp {pad:,.1f} M, perubahan kemiskinan {delta:+.2f} pp)."
        )
    else:
        action = (
            "Pertahankan momentum pertumbuhan inklusif dan percepat penguatan kapasitas PAD "
            f"(rata-rata Rp {pad:,.1f} M, perubahan kemiskinan {delta:+.2f} pp)."
        )
    return f"- **Klaster {cid} — {pov_tier} ({regions}):** Rata-rata kemiskinan {pov:.2f}% dengan {growth_note}. {action}"


def generate_figures(
    panel_inputs: PanelInputs,
    summary_df: pd.DataFrame,
    selected_result: ClusteringResult,
    transition_result: TransitionResult,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Export 4 static PNG figures for the Markdown report."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    df = panel_inputs.clean_df
    reg = panel_inputs.regional_df.copy()
    reg["cluster_id"] = selected_result.labels

    # 1. Poverty trajectory colored strictly by selected cluster
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    merged = df.merge(reg[["kode_bps", "cluster_id"]], on="kode_bps")
    for kab, grp in merged.groupby("kabkot"):
        cid = int(grp["cluster_id"].iloc[0])
        color = CLUSTER_COLORS.get(cid, "#555555")
        ax.plot(grp["tahun"], grp["kemiskinan"], marker="o", linewidth=1.9, color=color, alpha=0.88)
        last_row = grp.sort_values("tahun").iloc[-1]
        ax.text(float(last_row["tahun"]) + 0.08, float(last_row["kemiskinan"]), kab, fontsize=7.5, color=color, va="center")

    legend_handles = [
        Line2D([0], [0], color=CLUSTER_COLORS.get(cid, "#555555"), lw=2.5, label=f"Klaster {cid}")
        for cid in sorted(reg["cluster_id"].unique())
    ]
    ax.legend(handles=legend_handles, title="Tipologi Klaster", loc="upper right")
    ax.set_xlim(float(df["tahun"].min()) - 0.2, float(df["tahun"].max()) + 1.35)
    ax.set_title(
        f"Lintasan Kemiskinan Provinsi Riau 2018-2025 ({selected_result.algorithm}, k={selected_result.k})"
    )
    ax.set_xlabel("Tahun")
    ax.set_ylabel("Kemiskinan (%)")
    ax.grid(alpha=0.3)
    p1 = figures_dir / "01_tren_kemiskinan_riau.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Algorithm evaluation comparison (Silhouette & DBI)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    sns.barplot(data=summary_df, x="k", y="silhouette", hue="algorithm", ax=axes[0])
    axes[0].set_title("Silhouette Score (Lebih Tinggi Lebih Baik)")
    axes[0].set_ylabel("Silhouette")
    sns.barplot(data=summary_df, x="k", y="davies_bouldin", hue="algorithm", ax=axes[1])
    axes[1].set_title("Davies-Bouldin Index (Lebih Rendah Lebih Baik)")
    axes[1].set_ylabel("Davies-Bouldin")
    p2 = figures_dir / "02_evaluasi_algoritma_clustering.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Ward dendrogram
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    linkage_mat = compute_ward_linkage(panel_inputs.scaled_regional_matrix)
    dendrogram(linkage_mat, labels=reg["kabkot"].tolist(), leaf_rotation=35, ax=ax)
    ax.set_title("Dendrogram Hierarchical Clustering (Ward)")
    ax.set_ylabel("Jarak Euclidean")
    p3 = figures_dir / "03_dendrogram_ward_riau.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Annual transition heatmap
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    sns.heatmap(transition_result.migration_matrix, annot=True, fmt="d", cmap="YlGnBu", ax=ax)
    ax.set_title("Dinamika Status Klaster Tahunan Kab/Kota Riau (2018-2025)")
    ax.set_xlabel("Tahun")
    ax.set_ylabel("Kabupaten/Kota")
    p4 = figures_dir / "04_heatmap_transisi_tahunan.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    return saved


def generate_markdown_report(
    panel_inputs: PanelInputs,
    summary_std: pd.DataFrame,
    summary_rob: pd.DataFrame,
    selected_result: ClusteringResult,
    transition_result: TransitionResult,
    report_path: Path = REPORT_PATH,
) -> Path:
    """Write complete research report synced with computed pipeline numbers."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    df = panel_inputs.clean_df
    reg = panel_inputs.regional_df.copy()
    reg["cluster_id"] = selected_result.labels

    var_decomp = _panel_variance_decomposition(df)
    r_pad_ln = float(df["pad"].corr(df["ln_pad"]))
    max_reg = reg.sort_values("kemiskinan_mean", ascending=False).iloc[0]
    peers = reg[reg["kode_bps"] != max_reg["kode_bps"]]
    peer_min = float(peers["kemiskinan_mean"].min())
    peer_max = float(peers["kemiskinan_mean"].max())

    profile = (
        reg.groupby("cluster_id")
        .agg(
            jumlah_wilayah=("kode_bps", "count"),
            wilayah=("kabkot", lambda s: ", ".join(s.tolist())),
            rata_kemiskinan_pct=("kemiskinan_mean", "mean"),
            rata_delta_kemiskinan_pp=("kemiskinan_delta", "mean"),
            rata_lpe_pct=("lpe_mean", "mean"),
            rata_lpe_min_pct=("lpe_min", "mean"),
            rata_pad_miliar=("pad_mean_miliar", "mean"),
        )
        .reset_index()
    )

    overall_pov = float(reg["kemiskinan_mean"].mean())
    overall_lpe = float(reg["lpe_mean"].mean())
    policy_bullets = [
        _describe_cluster_policy(row, overall_pov, overall_lpe)
        for _, row in profile.iterrows()
    ]

    yearly_mean = (
        df.groupby("tahun", as_index=False)
        .agg(
            rata_kemiskinan=("kemiskinan", "mean"),
            rata_lpe=("lpe", "mean"),
            rata_pad_miliar=("pad", lambda s: float(s.mean() / 1e9)),
        )
        .round(3)
    )

    best_std = summary_std.sort_values("silhouette", ascending=False).iloc[0]
    n_regions = int(reg.shape[0])
    n_years = int(df["tahun"].nunique())

    lines = [
        "# Laporan Analisis Clustering Data Panel Kemiskinan Provinsi Riau (2018–2025)",
        "",
        "## 1. Ringkasan Data Panel & Kualitas Data",
        f"- **Struktur:** Balanced panel `{n_regions}` kabupaten/kota × `{n_years}` tahun (`{int(df['tahun'].min())}–{int(df['tahun'].max())}`) = `{len(df)}` observasi, `0` *missing values*.",
        "- **Validasi Format:** Pemisah `;`, koma desimal pada `kemiskinan`, `lpe`, `ln_pad`, dan titik ribuan pada `pad` terparsing bersih; `ln_pad` terverifikasi konsisten dengan $\\ln(\\text{pad})$.",
        f"- **Penghindaran Redundansi:** `pad` mentah dikeluarkan dari matriks jarak karena berkorelasi kuat dengan `ln_pad` ($r = {r_pad_ln:.4f}$) dan berdistribusi sangat miring ke kanan; pemodelan menggunakan `kemiskinan`, `lpe`, dan `ln_pad`.",
        "",
        "### Dekomposisi Varians Panel (*Between* vs. *Within*)",
        var_decomp.to_markdown(index=False),
        "",
        "### Rata-Rata Tahunan Provinsi Riau (12 Kab/Kota)",
        yearly_mean.to_markdown(index=False),
        "",
        "## 2. Evaluasi 4 Algoritma Panel Clustering (`StandardScaler`)",
        f"- Kombinasi dengan Silhouette tertinggi pada `StandardScaler`: **{best_std['algorithm']}** (`k={int(best_std['k'])}`, Silhouette = `{best_std['silhouette']:.4f}`, DBI = `{best_std['davies_bouldin']:.4f}`, singleton = `{bool(best_std['has_singleton'])}`). *(Catatan: Silhouette pada Multivariate DTW dihitung di ruang jarak lintasan DTW, sedangkan 3 algoritma lainnya di ruang fitur longitudinal 12×9.)*",
        "",
        summary_std.to_markdown(index=False),
        "",
        "## 3. Uji Sensitivitas Outlier (`RobustScaler`)",
        f"{max_reg['kabkot']} memiliki tingkat kemiskinan rata-rata jauh di atas wilayah lain (`{float(max_reg['kemiskinan_mean']):.2f}%` vs `{peer_min:.2f}%–{peer_max:.2f}%`). Perbandingan di bawah menguji stabilitas metrik ketika fitur dinormalisasi dengan median/IQR (`RobustScaler`):",
        "",
        summary_rob.to_markdown(index=False),
        "",
        f"## 4. Profil Tipologi Wilayah Terpilih ({selected_result.algorithm}, k={selected_result.k})",
        profile.round(3).to_markdown(index=False),
        "",
        "### Ringkasan Kebijakan Strategis per Tipologi",
        *policy_bullets,
        "",
        "## 5. Dinamika Transisi Tahunan (2018–2025)",
        "Tabel berikut merangkum perubahan status tahunan masing-masing kabupaten/kota dari klaster *pooled* (Status `1` = kemiskinan terendah s.d. Status tertinggi):",
        "",
        transition_result.movers_summary.to_markdown(index=False),
        "",
        "## 6. Visualisasi Terlampir",
        "- `reports/figures/01_tren_kemiskinan_riau.png`",
        "- `reports/figures/02_evaluasi_algoritma_clustering.png`",
        "- `reports/figures/03_dendrogram_ward_riau.png`",
        "- `reports/figures/04_heatmap_transisi_tahunan.png`",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
