from src.config import RAW_DATA_PATH
from src.data_loader import load_panel_data
from src.preprocessing import prepare_clustering_inputs
from src.transition import compute_annual_transitions
from app.charts import plot_sankey_periods


def test_annual_transition_shapes_and_sankey_conservation():
    df = load_panel_data(RAW_DATA_PATH)
    inputs = prepare_clustering_inputs(df, "standard")
    res = compute_annual_transitions(inputs, k=3)

    assert res.panel_labeled_df.shape[0] == 96
    assert set(res.panel_labeled_df["cluster_id"].unique()) == {1, 2, 3}
    assert res.migration_matrix.shape == (12, 8)
    assert res.yearly_transitions["count"].sum() == 84

    # 4 milestone years (2019 -> 2020 -> 2022 -> 2025) = 3 steps * 12 regions = 36
    flows = res.period_sankey_flows
    assert flows["count"].sum() == 36
    assert {"source", "target", "source_status", "target_status", "count", "regions"}.issubset(
        flows.columns
    )
    # 2020 shock must be visible: Pekanbaru & Dumai move Status 1 -> Status 2 from 2019 to 2020
    shock_down = flows[
        (flows["source"].str.startswith("2019"))
        & (flows["source_status"] == 1)
        & (flows["target_status"] == 2)
    ]
    assert len(shock_down) == 1
    assert shock_down.iloc[0]["count"] == 2
    assert "Pekanbaru" in shock_down.iloc[0]["regions"]
    assert "Dumai" in shock_down.iloc[0]["regions"]

    fig = plot_sankey_periods(flows)
    assert len(fig.data) == 1
    assert fig.data[0].type == "sankey"
