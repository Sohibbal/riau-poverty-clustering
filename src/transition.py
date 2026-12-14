"""Annual pooled panel clustering and cluster migration/Sankey analysis."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src.clustering import reorder_labels_by_poverty
from src.config import RANDOM_STATE
from src.preprocessing import PanelInputs

SANKEY_MILESTONES: tuple[tuple[int, str], ...] = (
    (2019, "2019 Pra-Pandemi"),
    (2020, "2020 Syok COVID-19"),
    (2022, "2022 Awal Pemulihan"),
    (2025, "2025 Terbaru"),
)


@dataclass(frozen=True)
class TransitionResult:
    """Outputs of annual panel cluster migration analysis."""

    k: int
    panel_labeled_df: pd.DataFrame
    migration_matrix: pd.DataFrame
    yearly_transitions: pd.DataFrame
    period_sankey_flows: pd.DataFrame
    movers_summary: pd.DataFrame


def _period_label(year: int) -> str:
    if year <= 2019:
        return "Pra-Pandemi (2018-2019)"
    if year <= 2021:
        return "Syok Pandemi (2020-2021)"
    return "Pemulihan (2022-2025)"


def compute_annual_transitions(
    panel_inputs: PanelInputs,
    k: int = 3,
    random_state: int = RANDOM_STATE,
) -> TransitionResult:
    """Cluster all 96 (region, year) observations and track cluster transitions over time."""
    if k < 2 or k >= 12:
        raise ValueError(f"Jumlah klaster k={k} tidak valid.")

    df = panel_inputs.clean_df.copy()
    model = KMeans(n_clusters=k, n_init=20, random_state=random_state)
    raw_labels = model.fit_predict(panel_inputs.pooled_scaled)
    poverty_vals = df["kemiskinan"].to_numpy(dtype=np.float64)
    ordered_labels = reorder_labels_by_poverty(raw_labels, poverty_vals)

    df["cluster_id"] = ordered_labels
    df["cluster_label"] = df["cluster_id"].map(lambda c: f"Status {c}")
    df["periode"] = df["tahun"].map(_period_label)

    migration_matrix = df.pivot(index="kabkot", columns="tahun", values="cluster_id").sort_index()

    pair_rows: list[dict[str, object]] = []
    for _, grp in df.groupby("kode_bps"):
        grp = grp.sort_values("tahun")
        years = grp["tahun"].tolist()
        clusters = grp["cluster_id"].tolist()
        for idx in range(len(years) - 1):
            pair_rows.append(
                {
                    "tahun_from": years[idx],
                    "tahun_to": years[idx + 1],
                    "cluster_from": clusters[idx],
                    "cluster_to": clusters[idx + 1],
                }
            )
    yearly_transitions = (
        pd.DataFrame(pair_rows)
        .groupby(["tahun_from", "tahun_to", "cluster_from", "cluster_to"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )

    # Milestone-year transitions (2019 -> 2020 -> 2022 -> 2025) preserve shock visibility
    milestone_years = [yr for yr, _ in SANKEY_MILESTONES]
    milestone_labels = dict(SANKEY_MILESTONES)
    status_pivot = df[df["tahun"].isin(milestone_years)].pivot(
        index=["kode_bps", "kabkot"], columns="tahun", values="cluster_id"
    ).reset_index()

    sankey_raw: list[dict[str, object]] = []
    for _, row in status_pivot.iterrows():
        kab = str(row["kabkot"])
        for idx in range(len(milestone_years) - 1):
            yr_from, yr_to = milestone_years[idx], milestone_years[idx + 1]
            s_from, s_to = int(row[yr_from]), int(row[yr_to])
            sankey_raw.append(
                {
                    "source_year": yr_from,
                    "target_year": yr_to,
                    "source_status": s_from,
                    "target_status": s_to,
                    "source": f"{milestone_labels[yr_from]}: Status {s_from}",
                    "target": f"{milestone_labels[yr_to]}: Status {s_to}",
                    "kabkot": kab,
                }
            )

    period_sankey_flows = (
        pd.DataFrame(sankey_raw)
        .groupby(
            ["source_year", "target_year", "source_status", "target_status", "source", "target"],
            as_index=False,
        )
        .agg(
            count=("kabkot", "count"),
            regions=("kabkot", lambda s: ", ".join(sorted(s.tolist()))),
        )
        .sort_values(["source_year", "source_status", "target_status"])
        .reset_index(drop=True)
    )

    mover_rows: list[dict[str, object]] = []
    for kode, grp in df.groupby("kode_bps"):
        grp = grp.sort_values("tahun")
        seq = grp["cluster_id"].tolist()
        n_changes = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        mover_rows.append(
            {
                "kode_bps": kode,
                "kabkot": grp["kabkot"].iloc[0],
                "status_2018": seq[0],
                "status_2020": seq[2],
                "status_2025": seq[-1],
                "n_transitions": n_changes,
                "lintasan_status": " -> ".join(str(x) for x in seq),
            }
        )
    movers_summary = pd.DataFrame(mover_rows).sort_values(
        ["n_transitions", "kode_bps"], ascending=[False, True]
    ).reset_index(drop=True)

    return TransitionResult(
        k=k,
        panel_labeled_df=df,
        migration_matrix=migration_matrix,
        yearly_transitions=yearly_transitions,
        period_sankey_flows=period_sankey_flows,
        movers_summary=movers_summary,
    )
