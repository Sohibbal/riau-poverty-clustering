"""End-to-end CLI pipeline producing processed data, figures, and Markdown report."""

import json
from pathlib import Path

from src.clustering import ALGORITHM_NAMES, run_all_clustering
from src.config import K_VALUES, PROCESSED_DIR, RAW_DATA_PATH, REPORT_PATH
from src.data_loader import load_panel_data
from src.preprocessing import prepare_clustering_inputs
from src.reporting import generate_figures, generate_markdown_report
from src.transition import compute_annual_transitions


def run_full_pipeline(
    scaler_type: str = "standard",
    default_alg: str = "K-Medoids (PAM)",
    default_k: int = 3,
) -> dict[str, Path]:
    """Execute ingestion, preprocessing, clustering, transition, and report export."""
    if scaler_type not in ("standard", "robust"):
        raise ValueError(f"scaler_type tidak dikenal: {scaler_type!r}. Gunakan 'standard' atau 'robust'.")
    if default_alg not in ALGORITHM_NAMES:
        raise ValueError(f"default_alg tidak dikenal: {default_alg!r}. Pilih dari {ALGORITHM_NAMES}.")
    if default_k not in K_VALUES:
        raise ValueError(f"default_k={default_k} tidak valid; pilih dari {K_VALUES}.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    clean_df = load_panel_data(RAW_DATA_PATH)
    inputs_std = prepare_clustering_inputs(clean_df, scaler_type="standard")
    inputs_rob = prepare_clustering_inputs(clean_df, scaler_type="robust")

    active_inputs = inputs_std if scaler_type == "standard" else inputs_rob
    results_active, summary_active = run_all_clustering(active_inputs)
    _, summary_std = run_all_clustering(inputs_std)
    _, summary_rob = run_all_clustering(inputs_rob)

    selected = next(
        r for r in results_active if r.algorithm == default_alg and r.k == default_k
    )
    transition_res = compute_annual_transitions(active_inputs, k=default_k)

    clean_parquet = PROCESSED_DIR / "clean_panel.parquet"
    clean_csv = PROCESSED_DIR / "clean_panel.csv"
    reg_csv = PROCESSED_DIR / "regional_features.csv"
    summary_json = PROCESSED_DIR / "clustering_summary.json"
    transition_csv = PROCESSED_DIR / "transition_labels.csv"

    clean_df.to_parquet(clean_parquet, index=False)
    clean_df.to_csv(clean_csv, index=False)

    reg_out = active_inputs.regional_df.copy()
    reg_out["selected_cluster"] = selected.labels
    reg_out.to_csv(reg_csv, index=False)

    summary_json.write_text(
        json.dumps(summary_active.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )
    transition_res.panel_labeled_df.to_csv(transition_csv, index=False)

    generate_figures(active_inputs, summary_active, selected, transition_res)
    generate_markdown_report(
        active_inputs, summary_std, summary_rob, selected, transition_res, REPORT_PATH
    )

    return {
        "clean_parquet": clean_parquet,
        "clean_csv": clean_csv,
        "regional_features": reg_csv,
        "clustering_summary": summary_json,
        "transition_labels": transition_csv,
        "report": REPORT_PATH,
    }


if __name__ == "__main__":
    outputs = run_full_pipeline()
    for name, path in outputs.items():
        print(f"{name}: {path}")
