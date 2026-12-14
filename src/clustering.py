"""Panel clustering algorithms (K-Means, K-Medoids PAM, Hierarchical Ward, Multivariate DTW)."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from src.config import K_VALUES, RANDOM_STATE
from src.preprocessing import PanelInputs

ALGORITHM_NAMES: tuple[str, ...] = (
    "K-Means",
    "K-Medoids (PAM)",
    "Hierarchical (Ward)",
    "Multivariate DTW",
)


@dataclass(frozen=True)
class ClusteringResult:
    """Container for one clustering run and its validation metrics."""

    algorithm: str
    k: int
    scaler_type: str
    labels: np.ndarray
    silhouette: float
    davies_bouldin: float
    calinski_harabasz: float
    min_cluster_size: int
    has_singleton: bool
    cluster_sizes: dict[int, int]


def reorder_labels_by_poverty(labels: np.ndarray, poverty_means: np.ndarray) -> np.ndarray:
    """Remap arbitrary cluster IDs to 1..k sorted by ascending mean poverty."""
    unique_ids = np.unique(labels)
    ordered_ids = sorted(unique_ids, key=lambda cid: float(poverty_means[labels == cid].mean()))
    mapping = {old: new_idx + 1 for new_idx, old in enumerate(ordered_ids)}
    return np.array([mapping[cid] for cid in labels], dtype=np.int64)


def _pam_from_distance_matrix(dist_matrix: np.ndarray, k: int, max_iter: int = 100) -> np.ndarray:
    """Deterministic Partitioning Around Medoids (Build + Swap) on a square distance matrix."""
    n = dist_matrix.shape[0]
    medoids: list[int] = [int(np.argmin(dist_matrix.sum(axis=1)))]
    while len(medoids) < k:
        best_candidate = -1
        best_gain = -np.inf
        cur_min_dist = dist_matrix[:, medoids].min(axis=1)
        for cand in range(n):
            if cand in medoids:
                continue
            gain = float(np.maximum(0.0, cur_min_dist - dist_matrix[:, cand]).sum())
            if gain > best_gain:
                best_gain = gain
                best_candidate = cand
        medoids.append(best_candidate)

    medoid_set = list(medoids)
    for _ in range(max_iter):
        cur_cost = float(dist_matrix[:, medoid_set].min(axis=1).sum())
        best_swap: tuple[int, int] | None = None
        best_cost = cur_cost
        for m_idx in range(k):
            for cand in range(n):
                if cand in medoid_set:
                    continue
                trial = medoid_set.copy()
                trial[m_idx] = cand
                cost = float(dist_matrix[:, trial].min(axis=1).sum())
                if cost + 1e-12 < best_cost:
                    best_cost = cost
                    best_swap = (m_idx, cand)
        if best_swap is None:
            break
        medoid_set[best_swap[0]] = best_swap[1]

    assigned = np.argmin(dist_matrix[:, medoid_set], axis=1)
    return assigned.astype(np.int64)


def _multivariate_dtw(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """Exact multivariate DTW distance between two (T, F) sequences using Euclidean step cost."""
    t_a, t_b = seq_a.shape[0], seq_b.shape[0]
    step_cost = cdist(seq_a, seq_b, metric="euclidean")
    dp = np.full((t_a + 1, t_b + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, t_a + 1):
        for j in range(1, t_b + 1):
            dp[i, j] = step_cost[i - 1, j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[t_a, t_b])


def compute_dtw_distance_matrix(tensor_3d: np.ndarray) -> np.ndarray:
    """Compute symmetric (N, N) pairwise multivariate DTW distance matrix."""
    n = tensor_3d.shape[0]
    dist = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = _multivariate_dtw(tensor_3d[i], tensor_3d[j])
            dist[i, j] = d
            dist[j, i] = d
    return dist


def compute_ward_linkage(X: np.ndarray) -> np.ndarray:
    """Compute Ward hierarchical linkage matrix for dendrogram plotting."""
    return linkage(X, method="ward")


def run_clustering(
    panel_inputs: PanelInputs,
    algorithm: str,
    k: int,
    random_state: int = RANDOM_STATE,
) -> ClusteringResult:
    """Run one clustering algorithm for k clusters and compute evaluation metrics."""
    n_regions = panel_inputs.regional_df.shape[0]
    if k < 2 or k >= n_regions:
        raise ValueError(f"Jumlah klaster k={k} tidak valid; harus memenuhi 2 <= k < {n_regions}.")
    if algorithm not in ALGORITHM_NAMES:
        raise ValueError(f"Algoritma tidak dikenal: {algorithm!r}. Pilih dari {ALGORITHM_NAMES}.")

    X_long = panel_inputs.scaled_regional_matrix
    poverty_means = panel_inputs.regional_df["kemiskinan_mean"].to_numpy(dtype=np.float64)

    if algorithm == "K-Means":
        model = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        raw_labels = model.fit_predict(X_long)
        labels = reorder_labels_by_poverty(raw_labels, poverty_means)
        sil = float(silhouette_score(X_long, labels))
        dbi = float(davies_bouldin_score(X_long, labels))
        chi = float(calinski_harabasz_score(X_long, labels))
    elif algorithm == "K-Medoids (PAM)":
        dist_euc = cdist(X_long, X_long, metric="euclidean")
        raw_labels = _pam_from_distance_matrix(dist_euc, k=k)
        labels = reorder_labels_by_poverty(raw_labels, poverty_means)
        sil = float(silhouette_score(dist_euc, labels, metric="precomputed"))
        dbi = float(davies_bouldin_score(X_long, labels))
        chi = float(calinski_harabasz_score(X_long, labels))
    elif algorithm == "Hierarchical (Ward)":
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
        raw_labels = model.fit_predict(X_long)
        labels = reorder_labels_by_poverty(raw_labels, poverty_means)
        sil = float(silhouette_score(X_long, labels))
        dbi = float(davies_bouldin_score(X_long, labels))
        chi = float(calinski_harabasz_score(X_long, labels))
    else:  # Multivariate DTW
        dist_dtw = compute_dtw_distance_matrix(panel_inputs.tensor_3d)
        raw_labels = _pam_from_distance_matrix(dist_dtw, k=k)
        labels = reorder_labels_by_poverty(raw_labels, poverty_means)
        sil = float(silhouette_score(dist_dtw, labels, metric="precomputed"))
        dbi = float(davies_bouldin_score(panel_inputs.flattened_3d, labels))
        chi = float(calinski_harabasz_score(panel_inputs.flattened_3d, labels))

    unique, counts = np.unique(labels, return_counts=True)
    cluster_sizes = {int(cid): int(cnt) for cid, cnt in zip(unique, counts)}
    min_size = int(counts.min())

    return ClusteringResult(
        algorithm=algorithm,
        k=k,
        scaler_type=panel_inputs.scaler_type,
        labels=labels,
        silhouette=sil,
        davies_bouldin=dbi,
        calinski_harabasz=chi,
        min_cluster_size=min_size,
        has_singleton=(min_size == 1),
        cluster_sizes=cluster_sizes,
    )


def run_all_clustering(
    panel_inputs: PanelInputs,
    k_values: tuple[int, ...] = K_VALUES,
) -> tuple[list[ClusteringResult], pd.DataFrame]:
    """Run all 4 algorithms across k_values and return results + summary table."""
    results: list[ClusteringResult] = []
    rows: list[dict[str, object]] = []
    for alg in ALGORITHM_NAMES:
        for k in k_values:
            res = run_clustering(panel_inputs, algorithm=alg, k=k)
            results.append(res)
            rows.append(
                {
                    "algorithm": res.algorithm,
                    "k": res.k,
                    "scaler_type": res.scaler_type,
                    "silhouette": round(res.silhouette, 4),
                    "davies_bouldin": round(res.davies_bouldin, 4),
                    "calinski_harabasz": round(res.calinski_harabasz, 4),
                    "min_cluster_size": res.min_cluster_size,
                    "has_singleton": res.has_singleton,
                    "cluster_sizes": str(res.cluster_sizes),
                }
            )
    return results, pd.DataFrame(rows)
