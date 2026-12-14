from pathlib import Path
import pytest

from src.clustering import run_clustering
from src.config import RAW_DATA_PATH
from src.data_loader import load_panel_data
from src.pipeline import run_full_pipeline
from src.preprocessing import prepare_clustering_inputs
from src.reporting import generate_figures, generate_markdown_report
from src.transition import compute_annual_transitions


def test_pipeline_rejects_invalid_arguments():
    with pytest.raises(ValueError, match="scaler_type"):
        run_full_pipeline(scaler_type="minmax")
    with pytest.raises(ValueError, match="default_alg"):
        run_full_pipeline(default_alg="UnknownAlg")
    with pytest.raises(ValueError, match="default_k"):
        run_full_pipeline(default_k=9)


def test_reporting_narrative_and_figures_match_actual_clusters(tmp_path: Path):
    df = load_panel_data(RAW_DATA_PATH)
    inputs_std = prepare_clustering_inputs(df, "standard")
    inputs_rob = prepare_clustering_inputs(df, "robust")
    from src.clustering import run_all_clustering

    _, summary_std = run_all_clustering(inputs_std)
    _, summary_rob = run_all_clustering(inputs_rob)
    selected = run_clustering(inputs_std, "K-Medoids (PAM)", k=3)
    trans = compute_annual_transitions(inputs_std, k=3)

    figs = generate_figures(inputs_std, summary_std, selected, trans, figures_dir=tmp_path / "figs")
    assert len(figs) == 4
    for fig_path in figs:
        assert fig_path.exists() and fig_path.stat().st_size > 1000

    report_path = generate_markdown_report(
        inputs_std, summary_std, summary_rob, selected, trans, report_path=tmp_path / "report.md"
    )
    text = report_path.read_text(encoding="utf-8")
    # Must NOT contain the inverted hardcoded claim about Klaster 2 having slower LPE when Klaster 2 has higher LPE (3.901% vs 2.959%)
    assert "mengalami perlambatan LPE" not in text
    assert "Klaster 1" in text and "Klaster 2" in text and "Klaster 3" in text
