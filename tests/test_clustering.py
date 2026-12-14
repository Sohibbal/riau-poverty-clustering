import numpy as np
import pytest

from src.config import RAW_DATA_PATH
from src.data_loader import load_panel_data
from src.preprocessing import prepare_clustering_inputs
from src.clustering import (
    ALGORITHM_NAMES,
    compute_dtw_distance_matrix,
    reorder_labels_by_poverty,
    run_all_clustering,
    run_clustering,
)


def test_reorder_labels_by_poverty_is_monotonic():
    raw_labels = np.array([2, 2, 0, 1])
    poverty = np.array([25.0, 8.0, 3.0, 3.5])
    ordered = reorder_labels_by_poverty(raw_labels, poverty)
    # Cluster means: raw=0 -> 3.0 (1), raw=1 -> 3.5 (2), raw=2 -> 16.5 (3)
    assert ordered.tolist() == [3, 3, 1, 2]


def test_dtw_distance_matrix_is_symmetric_and_zero_diagonal():
    df = load_panel_data(RAW_DATA_PATH)
    inputs = prepare_clustering_inputs(df, "standard")
    dist = compute_dtw_distance_matrix(inputs.tensor_3d)
    assert dist.shape == (12, 12)
    assert np.allclose(np.diag(dist), 0.0)
    assert np.allclose(dist, dist.T)
    assert np.all(dist >= 0.0)


def test_all_four_algorithms_produce_valid_deterministic_results():
    df = load_panel_data(RAW_DATA_PATH)
    inputs = prepare_clustering_inputs(df, "standard")
    results, summary_df = run_all_clustering(inputs, k_values=(2, 3, 4))
    assert len(results) == 4 * 3
    assert summary_df.shape[0] == 12
    assert not summary_df[["silhouette", "davies_bouldin", "calinski_harabasz"]].isna().any().any()

    for alg in ALGORITHM_NAMES:
        r1 = run_clustering(inputs, alg, k=3)
        r2 = run_clustering(inputs, alg, k=3)
        assert np.array_equal(r1.labels, r2.labels)
        assert set(r1.labels.tolist()) == {1, 2, 3}
        pov = inputs.regional_df["kemiskinan_mean"].to_numpy()
        means = [pov[r1.labels == cid].mean() for cid in (1, 2, 3)]
        assert means == sorted(means)


def test_rejects_invalid_k_and_unknown_algorithm():
    df = load_panel_data(RAW_DATA_PATH)
    inputs = prepare_clustering_inputs(df, "standard")
    with pytest.raises(ValueError, match="k"):
        run_clustering(inputs, "K-Means", k=1)
    with pytest.raises(ValueError, match="k"):
        run_clustering(inputs, "K-Means", k=12)
    with pytest.raises(ValueError, match="Algoritma"):
        run_clustering(inputs, "DBSCAN", k=3)


def test_singleton_flag_and_robust_scaler_clustering():
    df = load_panel_data(RAW_DATA_PATH)
    std_inputs = prepare_clustering_inputs(df, "standard")
    pam_3 = run_clustering(std_inputs, "K-Medoids (PAM)", k=3)
    assert pam_3.has_singleton is True
    assert pam_3.min_cluster_size == 1

    rob_inputs = prepare_clustering_inputs(df, "robust")
    rob_results, rob_summary = run_all_clustering(rob_inputs, k_values=(2, 3, 4))
    assert len(rob_results) == 12
    assert not rob_summary[["silhouette", "davies_bouldin", "calinski_harabasz"]].isna().any().any()
