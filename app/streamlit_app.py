"""Interactive Streamlit dashboard for Riau poverty panel clustering."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from app.charts import (
    plot_3d_scatter,
    plot_cluster_profiles,
    plot_model_comparison,
    plot_sankey_periods,
    plot_trajectories,
    plot_transition_heatmap,
    plot_ward_dendrogram_plotly,
)
from app.map_view import build_riau_map, load_riau_geojson
from src.clustering import ALGORITHM_NAMES, run_all_clustering, run_clustering
from src.config import RAW_DATA_PATH
from src.data_loader import load_panel_data
from src.preprocessing import prepare_clustering_inputs
from src.transition import compute_annual_transitions

st.set_page_config(page_title="Clustering Data Panel Kemiskinan Riau", layout="wide")


def _apply_theme_css(dark_mode: bool) -> None:
    """Apply consistent Light or Dark theme palette across cards, charts, tables, and dropdowns."""
    if dark_mode:
        bg, sidebar_bg, card_bg, header_bg, hover_bg, text, muted, border = (
            "#0e1117",
            "#161b22",
            "#1c2128",
            "#242b35",
            "#2d333b",
            "#f0f2f6",
            "#9aa0a6",
            "#30363d",
        )
    else:
        bg, sidebar_bg, card_bg, header_bg, hover_bg, text, muted, border = (
            "#ffffff",
            "#f8fafc",
            "#f1f5f9",
            "#e2e8f0",
            "#e2e8f0",
            "#0f172a",
            "#475569",
            "#cbd5e1",
        )

    st.markdown(
        f"""
        <style>
        :root {{
            --background-color: {bg};
            --secondary-background-color: {card_bg};
            --text-color: {text};
        }}
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background-color: {bg};
            color: {text};
        }}
        [data-testid="stHeader"] {{
            background-color: {bg};
        }}
        [data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {{
            background-color: {sidebar_bg};
            color: {text};
        }}
        [data-testid="stSidebar"] {{
            transition: transform 0.42s cubic-bezier(0.4, 0, 0.2, 1),
                        min-width 0.42s cubic-bezier(0.4, 0, 0.2, 1),
                        max-width 0.42s cubic-bezier(0.4, 0, 0.2, 1),
                        box-shadow 0.42s cubic-bezier(0.4, 0, 0.2, 1) !important;
        }}
        [data-testid="stSidebarContent"] {{
            transition: opacity 0.35s cubic-bezier(0.4, 0, 0.2, 1) !important;
        }}
        [data-testid="stSidebar"][aria-expanded="false"] [data-testid="stSidebarContent"] {{
            opacity: 0;
        }}
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {{
            color: {text} !important;
        }}
        [data-testid="stMetric"] {{
            background-color: {card_bg};
            border: 1px solid {border};
            border-radius: 8px;
            padding: 12px 14px;
        }}
        [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {{
            color: {text} !important;
        }}
        [data-testid="stPlotlyChart"] {{
            background-color: {card_bg};
            border: 1px solid {border};
            border-radius: 8px;
            padding: 6px;
            overflow: hidden;
        }}
        [data-testid="stTable"] {{
            background-color: {card_bg};
            border: 1px solid {border};
            border-radius: 8px;
            overflow: auto;
        }}
        [data-testid="stTable"] table {{
            background-color: {card_bg} !important;
            color: {text} !important;
            border-collapse: collapse;
        }}
        [data-testid="stTable"] thead tr th {{
            background-color: {header_bg} !important;
            color: {text} !important;
            border-color: {border} !important;
        }}
        [data-testid="stTable"] tbody tr td {{
            background-color: {card_bg} !important;
            color: {text} !important;
            border-color: {border} !important;
        }}
        [data-testid="stSelectbox"] > div:not([data-testid="stWidgetLabel"]),
        [data-testid="stSelectbox"] > div:not([data-testid="stWidgetLabel"]) > div,
        [data-testid="stSelectbox"] div[data-baseweb="select"],
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        [data-testid="stSelectbox"] div[data-baseweb="select"] div {{
            background-color: {card_bg} !important;
            color: {text} !important;
            border-color: {border} !important;
        }}
        [data-testid="stSelectbox"] input,
        [data-baseweb="select"] input {{
            background-color: transparent !important;
            color: {text} !important;
            -webkit-text-fill-color: {text} !important;
        }}
        [data-testid="stSelectbox"] button,
        [data-testid="stSelectbox"] svg,
        [data-baseweb="select"] span,
        [data-baseweb="select"] svg {{
            background-color: transparent !important;
            color: {text} !important;
            fill: {text} !important;
        }}
        [data-baseweb="popover"],
        [data-baseweb="popover"] > div,
        [data-baseweb="menu"],
        [data-testid="stSelectboxVirtualDropdown"],
        [data-testid="stSelectboxVirtualDropdown"] div,
        [data-testid="stSelectboxVirtualDropdown"] ul,
        [data-testid="stSelectboxVirtualDropdown"] li,
        [data-testid="stSelectboxVirtualDropdown"] span,
        ul[role="listbox"],
        li[role="option"] {{
            background-color: {card_bg} !important;
            color: {text} !important;
        }}
        [data-baseweb="popover"] > div {{
            border: 1px solid {border} !important;
            border-radius: 8px !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] li:hover,
        [data-testid="stSelectboxVirtualDropdown"] li[aria-selected="true"],
        li[role="option"]:hover,
        li[role="option"][aria-selected="true"] {{
            background-color: {hover_bg} !important;
            color: {text} !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] li:hover span,
        [data-testid="stSelectboxVirtualDropdown"] li[aria-selected="true"] span {{
            background-color: transparent !important;
            color: {text} !important;
        }}
        [data-testid="stRadioGroup"] > *:not([data-selected="true"]):not(:has(input:checked)) [data-testid="stRadioOption"]:not([data-selected="true"]) > div > div:first-child {{
            background-color: {card_bg} !important;
            border: 1.5px solid {border} !important;
        }}
        [data-testid="stDownloadButton"] button {{
            background-color: {card_bg} !important;
            color: {text} !important;
            border: 1px solid {border} !important;
        }}
        [data-testid="stDownloadButton"] button:hover {{
            background-color: {hover_bg} !important;
        }}
        .stTabs [data-baseweb="tab"] {{
            color: {muted};
        }}
        .stTabs [aria-selected="true"] {{
            color: {text} !important;
        }}
        hr {{
            border-color: {border} !important;
        }}
        h1, h2, h3, h4, p, li, label {{
            color: {text};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def _load_clean_panel() -> pd.DataFrame:
    return load_panel_data(RAW_DATA_PATH)


@st.cache_data
def _load_geojson():
    return load_riau_geojson()


@st.cache_data
def _compute_dashboard_bundle(scaler_type: str, algorithm: str, k: int):
    clean_df = _load_clean_panel()
    panel_inputs = prepare_clustering_inputs(clean_df, scaler_type=scaler_type)
    result = run_clustering(panel_inputs, algorithm=algorithm, k=k)
    _, summary_active = run_all_clustering(panel_inputs)
    other_scaler = "robust" if scaler_type == "standard" else "standard"
    _, summary_other = run_all_clustering(prepare_clustering_inputs(clean_df, scaler_type=other_scaler))
    transition_res = compute_annual_transitions(panel_inputs, k=k)
    return panel_inputs, result, summary_active, summary_other, transition_res


def main() -> None:
    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = True
    dark_mode = bool(st.session_state["dark_mode"])
    _apply_theme_css(dark_mode)
    plotly_template = "plotly_dark" if dark_mode else "plotly_white"

    clean_df = _load_clean_panel()
    geojson_data = _load_geojson()
    region_names = ["Semua Wilayah"] + sorted(clean_df["kabkot"].unique().tolist())

    with st.sidebar:
        st.header("Parameter Pemodelan")
        algorithm = st.selectbox("Algoritma Klaster Utama", ALGORITHM_NAMES, index=1)
        k = st.radio("Jumlah Klaster (k)", [2, 3, 4], index=1, horizontal=True)
        scaler_type = st.selectbox("Metode Scaling", ["standard", "robust"], index=0)
        focus_year = st.slider("Tahun Fokus Peta", min_value=2018, max_value=2025, value=2025)
        color_by = st.selectbox(
            "Pewarnaan Peta",
            ["cluster_id", "kemiskinan", "lpe", "pad"],
            format_func=lambda v: {
                "cluster_id": "Klaster Utama",
                "kemiskinan": "Kemiskinan (%)",
                "lpe": "LPE (%)",
                "pad": "PAD (Miliar Rp)",
            }[v],
        )
        spotlight_region = st.selectbox("Sorot Kabupaten/Kota", region_names, index=0)
        st.divider()
        st.header("Tampilan & Tema")
        st.toggle("Mode Gelap (Dark Mode)", key="dark_mode")

    st.title("Clustering Data Panel Kemiskinan Provinsi Riau (2018–2025)")

    panel_inputs, result, summary_df, summary_other, transition_res = _compute_dashboard_bundle(
        scaler_type=scaler_type, algorithm=algorithm, k=int(k)
    )

    reg_df = panel_inputs.regional_df.copy()
    reg_df["cluster_id"] = result.labels
    yr_df = clean_df[clean_df["tahun"] == focus_year][["kode_bps", "kemiskinan", "lpe", "pad"]]
    map_df = reg_df[["kode_bps", "kabkot", "cluster_id", "kemiskinan_delta"]].merge(
        yr_df, on="kode_bps"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Kabupaten/Kota", f"{len(reg_df)} wilayah")
    c2.metric("Silhouette Score", f"{result.silhouette:.4f}")
    c3.metric("Davies-Bouldin Index", f"{result.davies_bouldin:.4f}")
    c4.metric(
        "Singleton Outlier",
        "Ya (1 wilayah)" if result.has_singleton else "Tidak",
        help="Menandai apakah terdapat klaster beranggotakan tepat 1 wilayah (mis. Kepulauan Meranti).",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Peta Interaktif Riau",
            "Tipologi Lintasan Wilayah",
            "Dinamika & Transisi Tahunan",
            "Evaluasi Model & Data Explorer",
        ]
    )

    with tab1:
        fmap, used_geo = build_riau_map(map_df, color_by=color_by, geojson_data=geojson_data)
        if not used_geo:
            st.info(
                "Berkas GeoJSON batas kab/kota Riau belum tersedia; menampilkan peta titik koordinat centroid."
            )
        st_folium(fmap, width=None, height=480, returned_objects=[])
        display_map_df = (
            map_df[map_df["kabkot"] == spotlight_region]
            if spotlight_region != "Semua Wilayah"
            else map_df
        )
        st.table(
            display_map_df.sort_values(["cluster_id", "kemiskinan"]).round(2),
            width="stretch",
            hide_index=True,
        )

    with tab2:
        metric_line = st.selectbox("Indikator Lintasan", ["kemiskinan", "lpe", "ln_pad"])
        traj_clean = (
            clean_df[clean_df["kabkot"] == spotlight_region]
            if spotlight_region != "Semua Wilayah"
            else clean_df
        )
        st.plotly_chart(
            plot_trajectories(traj_clean, reg_df, metric=metric_line, template=plotly_template),
            width="stretch",
            theme=None,
        )
        col_a, col_b = st.columns(2)
        col_a.plotly_chart(
            plot_3d_scatter(reg_df, result.labels, template=plotly_template),
            width="stretch",
            theme=None,
        )
        col_b.plotly_chart(
            plot_cluster_profiles(reg_df, result.labels, template=plotly_template),
            width="stretch",
            theme=None,
        )
        st.subheader("Anggota Klaster & Ringkasan Tipologi (2018–2025)")
        cluster_members = reg_df[
            ["kode_bps", "kabkot", "cluster_id", "kemiskinan_mean", "kemiskinan_delta", "lpe_mean", "pad_mean_miliar"]
        ].sort_values(["cluster_id", "kemiskinan_mean"]).round(2)
        st.table(cluster_members, width="stretch", hide_index=True)
        st.plotly_chart(
            plot_ward_dendrogram_plotly(
                panel_inputs.scaled_regional_matrix,
                reg_df["kabkot"].tolist(),
                template=plotly_template,
            ),
            width="stretch",
            theme=None,
        )

    with tab3:
        st.plotly_chart(
            plot_transition_heatmap(transition_res.migration_matrix, template=plotly_template),
            width="stretch",
            theme=None,
        )
        st.plotly_chart(
            plot_sankey_periods(transition_res.period_sankey_flows, template=plotly_template),
            width="stretch",
            theme=None,
        )
        st.table(transition_res.movers_summary, width="stretch", hide_index=True)

    with tab4:
        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.plotly_chart(
            plot_model_comparison(summary_df, "silhouette", template=plotly_template),
            width="stretch",
            theme=None,
        )
        col_m2.plotly_chart(
            plot_model_comparison(summary_df, "davies_bouldin", template=plotly_template),
            width="stretch",
            theme=None,
        )
        col_m3.plotly_chart(
            plot_model_comparison(summary_df, "calinski_harabasz", template=plotly_template),
            width="stretch",
            theme=None,
        )

        st.subheader("Sensitivitas Outlier: StandardScaler vs RobustScaler")
        comp_df = summary_df.merge(
            summary_other[["algorithm", "k", "silhouette", "davies_bouldin", "has_singleton"]],
            on=["algorithm", "k"],
            suffixes=(f"_{scaler_type}", f"_{'robust' if scaler_type == 'standard' else 'standard'}"),
        ).round(4)
        st.table(comp_df, width="stretch", hide_index=True)

        st.subheader("Data Panel Bersih (2018–2025)")
        explorer_df = (
            clean_df[clean_df["kabkot"] == spotlight_region]
            if spotlight_region != "Semua Wilayah"
            else clean_df
        ).round(4)
        st.table(explorer_df, width="stretch", height=360, hide_index=True)
        st.download_button(
            "Unduh Data Panel Bersih (CSV)",
            data=clean_df.to_csv(index=False).encode("utf-8"),
            file_name="clean_panel_riau_2018_2025.csv",
            mime="text/csv",
        )

    st.divider()
    footer_color = "#9aa0a6" if dark_mode else "#475569"
    st.markdown(
        f"""<div style='text-align: center; color: {footer_color}; font-size: 0.9rem;'>
        Dibuat oleh
        <a href="https://www.linkedin.com/in/msohibbal/" target="_blank" rel="noopener noreferrer"
           style='color: inherit; font-weight: 700; text-decoration: underline;'>M. Sohibbal</a>
        dan
        <a href="https://www.linkedin.com/in/yuri-marisa/" target="_blank" rel="noopener noreferrer"
           style='color: inherit; font-weight: 700; text-decoration: underline;'>Yuri Marisa</a>
        · Dashboard Clustering Data Panel Kemiskinan Provinsi Riau (2018–2025)
        </div>""",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
