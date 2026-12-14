from pathlib import Path
from streamlit.testing.v1 import AppTest

from app.charts import plot_3d_scatter, plot_cluster_profiles, plot_model_comparison, plot_sankey_periods
from src.config import RAW_DATA_PATH
from src.data_loader import load_panel_data
from src.preprocessing import prepare_clustering_inputs
from src.clustering import run_all_clustering, run_clustering
from src.transition import compute_annual_transitions

APP_PATH = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"


def test_streamlit_app_renders_without_exceptions_or_deprecations(caplog):
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4
    assert "use_container_width" not in caplog.text
    metric_labels = [m.label for m in at.metric]
    assert "Singleton Outlier" in metric_labels
    footer_text = "\n".join(m.value for m in at.markdown)
    assert "M. Sohibbal" in footer_text
    assert "Yuri Marisa" in footer_text
    assert "https://www.linkedin.com/in/msohibbal/" in footer_text
    assert "https://www.linkedin.com/in/yuri-marisa/" in footer_text
    assert 'target="_blank"' in footer_text


def test_streamlit_sidebar_controls_and_light_mode_consistency():
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    assert len(at.sidebar.toggle) >= 1
    assert at.sidebar.toggle[0].value is True
    assert at.sidebar.header[0].value == "Parameter Pemodelan"
    assert at.sidebar.header[-1].value == "Tampilan & Tema"

    # Switch to Light Mode and verify tables/dropdown/chart CSS & no dark canvas tables
    at.sidebar.toggle[0].set_value(False).run()
    at.sidebar.selectbox[0].set_value("Multivariate DTW").run()
    at.sidebar.radio[0].set_value(4).run()
    assert not at.exception

    assert len(at.table) >= 5
    assert len(at.dataframe) == 0

    all_subheaders = "\n".join(s.value for s in at.subheader)
    assert "Sensitivitas Outlier" in all_subheaders
    assert "Data Panel Bersih" in all_subheaders
    assert "Anggota Klaster" in all_subheaders

    all_markdown = "\n".join(m.value for m in at.markdown)
    assert "#f1f5f9" in all_markdown.lower()
    assert "0.28s ease-in-out" not in all_markdown
    assert '[data-testid="stSidebar"]' in all_markdown
    assert "cubic-bezier(0.4, 0, 0.2, 1)" in all_markdown
    assert '[data-testid="stSelectbox"] input' in all_markdown
    assert '[data-testid="stSelectboxVirtualDropdown"]' in all_markdown
    assert '[data-testid="stRadioOption"]' in all_markdown
    assert '[data-testid="stTable"]' in all_markdown


def test_plotly_charts_match_card_surface_palette():
    df = load_panel_data(RAW_DATA_PATH)
    inputs = prepare_clustering_inputs(df, "standard")
    res = run_clustering(inputs, "K-Medoids (PAM)", k=3)
    _, summary_df = run_all_clustering(inputs)
    trans = compute_annual_transitions(inputs, k=3)

    for template, expected_bg in (("plotly_white", "#f1f5f9"), ("plotly_dark", "#1c2128")):
        figs = [
            plot_3d_scatter(inputs.regional_df, res.labels, template=template),
            plot_cluster_profiles(inputs.regional_df, res.labels, template=template),
            plot_sankey_periods(trans.period_sankey_flows, template=template),
            plot_model_comparison(summary_df, "silhouette", template=template),
        ]
        for fig in figs:
            assert fig.layout.paper_bgcolor == expected_bg
            assert fig.layout.plot_bgcolor == expected_bg
