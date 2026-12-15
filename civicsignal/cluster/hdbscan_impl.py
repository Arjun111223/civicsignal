# -*- coding: utf-8 -*-
"""A self-contained HDBSCAN implementation over precomputed distance matrices.

The reference `hdbscan` package is an optional dependency that is frequently
unavailable (it needs a C/C++ toolchain).  Because CivicSignal must run in a
plain Python environment - and because the project needs HDBSCAN on a *custom
fused metric* rather than a built-in one - the algorithm is implemented here
directly, following Campello, Moulavi and Sander (2013):

1. **Core distances** - the distance from each point to its ``min_samples``-th
   nearest neighbour, which converts density into a distance.
2. **Mutual reachability** - ``max(core_i, core_j, d_ij)``, which pushes sparse
   points away from dense regions without changing distances inside them.
3. **Minimum spanning tree / single-linkage hierarchy** over that transformed
   metric (SciPy's single linkage is exact here, since single linkage *is* the
   MST order).
4. **Condensed tree** - collapse splits that only shed fewer than
   ``min_cluster_size`` points, so the hierarchy keeps only real bifurcations.
5. **Cluster selection** - excess of mass (default) or leaf selection, with
   optional ``cluster_selection_epsilon`` merging.
6. **Labelling** with membership probabilities and GLOSH-style outlier scores.

Why HDBSCAN at all: complaint clusters have wildly different densities (a
well-known chowk generates 60 reports, a back lane generates 7), they are not
convex in the fused metric, and the number of persistent problems is unknown in
advance.  k-means and plain DBSCAN both fail on at least one of those counts.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

LOGGER = logging.getLogger(__name__)

CONDENSED_DTYPE = np.dtype(
    [("parent", np.int64), ("child", np.int64), ("lambda_val", np.float64),
     ("child_size", np.int64)]
)

__all__ = ["HDBSCAN", "HDBSCANResult", "mutual_reachability", "condense_tree"]


# --------------------------------------------------------------------------- #
# Steps 1-3
# --------------------------------------------------------------------------- #


def core_distances(distance_matrix: np.ndarray, min_samples: int) -> np.ndarray:
    """Distance to the ``min_samples``-th nearest neighbour of every point."""
    n = distance_matrix.shape[0]
    k = int(np.clip(min_samples, 1, n - 1))
    # ``np.partition`` with index k gives the (k+1)-th smallest including self (0).
    return np.partition(distance_matrix, k, axis=1)[:, k]


def mutual_reachability(distance_matrix: np.ndarray, min_samples: int) -> np.ndarray:
    """``max(core_i, core_j, d_ij)`` - the density-aware metric HDBSCAN builds on."""
    core = core_distances(distance_matrix, min_samples)
    mr = np.maximum(distance_matrix, core[:, None])
    np.maximum(mr, core[None, :], out=mr)
    np.fill_diagonal(mr, 0.0)
    return mr


def single_linkage_tree(mr: np.ndarray) -> np.ndarray:
    """SciPy linkage matrix of the single-linkage hierarchy over ``mr``."""
    condensed = squareform(mr, checks=False)
    return linkage(condensed, method="single")


# --------------------------------------------------------------------------- #
# Step 4: condensed tree
# --------------------------------------------------------------------------- #


def _bfs_hierarchy(tree: np.ndarray, root: int) -> List[int]:
    """All nodes beneath ``root`` in a SciPy linkage matrix, breadth first."""
    n = tree.shape[0] + 1
    frontier = [root]
    order: List[int] = []
    while frontier:
        order.extend(frontier)
        nxt: List[int] = []
        for node in frontier:
            if node >= n:
                row = tree[node - n]
                nxt.append(int(row[0]))
                nxt.append(int(row[1]))
        frontier = nxt
    return order


def condense_tree(linkage_matrix: np.ndarray, min_cluster_size: int = 5) -> np.ndarray:
    """Collapse the single-linkage hierarchy into HDBSCAN's condensed tree.

    Splits that merely shed a handful of points are treated as the parent
    cluster *losing* those points at that density level, not as a real split.
    """
    n = linkage_matrix.shape[0] + 1
    root = 2 * n - 2
    relabel: Dict[int, int] = {root: n}
    next_label = n + 1
    ignored: Set[int] = set()
    rows: List[Tuple[int, int, float, int]] = []

    def node_size(node: int) -> int:
        return 1 if node < n else int(linkage_matrix[node - n][3])

    def shed(parent_label: int, subtree_root: int, lam: float) -> None:
        for sub in _bfs_hierarchy(linkage_matrix, subtree_root):
            if sub < n:
                rows.append((parent_label, sub, lam, 1))
            ignored.add(sub)

    for node in _bfs_hierarchy(linkage_matrix, root):
        if node < n or node in ignored:
            continue
        left, right, dist = (
            int(linkage_matrix[node - n][0]),
            int(linkage_matrix[node - n][1]),
            float(linkage_matrix[node - n][2]),
        )
        lam = np.inf if dist <= 0.0 else 1.0 / dist
        left_size, right_size = node_size(left), node_size(right)
        parent_label = relabel[node]

        if left_size >= min_cluster_size and right_size >= min_cluster_size:
            # A genuine split: both sides survive as clusters in their own right.
            relabel[left] = next_label
            rows.append((parent_label, next_label, lam, left_size))
            next_label += 1
            relabel[right] = next_label
            rows.append((parent_label, next_label, lam, right_size))
            next_label += 1
        elif left_size < min_cluster_size and right_size < min_cluster_size:
            shed(parent_label, left, lam)
            shed(parent_label, right, lam)
        elif left_size < min_cluster_size:
            relabel[right] = parent_label
            shed(parent_label, left, lam)
        else:
            relabel[left] = parent_label
            shed(parent_label, right, lam)

    return np.array(rows, dtype=CONDENSED_DTYPE)


# --------------------------------------------------------------------------- #
# Step 5: stability and cluster selection
# --------------------------------------------------------------------------- #


def compute_stability(condensed: np.ndarray) -> Dict[int, float]:
    """Excess of mass of every cluster node in the condensed tree."""
    if condensed.size == 0:
        return {}
    births: Dict[int, float] = {}
    for parent, child, lam, size in condensed:
        if size > 1:
            births[int(child)] = float(lam)
    root = int(condensed["parent"].min())
    births[root] = 0.0

    stability: Dict[int, float] = {node: 0.0 for node in births}
    for parent, child, lam, size in condensed:
        parent = int(parent)
        birth = births.get(parent, 0.0)
        stability[parent] = stability.get(parent, 0.0) + (float(lam) - birth) * int(size)
    return stability


def _cluster_children(condensed: np.ndarray) -> Dict[int, List[int]]:
    children: Dict[int, List[int]] = {}
    for parent, child, _lam, size in condensed:
        if size > 1:
            children.setdefault(int(parent), []).append(int(child))
    return children


def _descendant_clusters(children: Dict[int, List[int]], node: int) -> List[int]:
    out: List[int] = []
    frontier = list(children.get(node, []))
    while frontier:
        current = frontier.pop()
        out.append(current)
        frontier.extend(children.get(current, []))
    return out


def select_clusters(
    condensed: np.ndarray,
    stability: Dict[int, float],
    *,
    method: str = "eom",
    allow_single_cluster: bool = False,
    cluster_selection_epsilon: float = 0.0,
) -> List[int]:
    """Choose which condensed-tree nodes become the final flat clusters."""
    if condensed.size == 0:
        return []
    root = int(condensed["parent"].min())
    children = _cluster_children(condensed)
    nodes = sorted((c for c in stability if c != root), reverse=True)

    if method == "leaf":
        selected = [node for node in list(nodes) + [root] if not children.get(node)]
        if not allow_single_cluster:
            selected = [c for c in selected if c != root]
    else:
        is_cluster = {node: True for node in nodes}
        working = dict(stability)
        for node in nodes:  # bottom-up: condensed labels increase with depth
            subtree = sum(working[c] for c in children.get(node, []) if c in working)
            if subtree > working[node]:
                is_cluster[node] = False
                working[node] = subtree
            else:
                for descendant in _descendant_clusters(children, node):
                    is_cluster[descendant] = False
        selected = [node for node in nodes if is_cluster.get(node)]
        if allow_single_cluster and not selected:
            selected = [root]

    if cluster_selection_epsilon > 0.0 and selected:
        selected = _apply_epsilon(condensed, children, selected, cluster_selection_epsilon, root)
    return sorted(set(selected))


def _apply_epsilon(
    condensed: np.ndarray,
    children: Dict[int, List[int]],
    selected: Sequence[int],
    epsilon: float,
    root: int,
) -> List[int]:
    """Merge selected clusters that are born at a distance below ``epsilon``."""
    birth_distance: Dict[int, float] = {}
    for parent, child, lam, size in condensed:
        if size > 1:
            birth_distance[int(child)] = np.inf if lam <= 0 else 1.0 / float(lam)
    parent_of = {child: parent for parent, kids in children.items() for child in kids}

    merged: Set[int] = set()
    for cluster in selected:
        node = cluster
        while True:
            parent = parent_of.get(node)
            if parent is None or parent == root:
                break
            if birth_distance.get(parent, np.inf) > epsilon:
                break
            node = parent
        merged.add(node)
    # Drop any cluster that is a descendant of another kept cluster.
    final = set(merged)
    for cluster in list(merged):
        for descendant in _descendant_clusters(children, cluster):
            final.discard(descendant)
    return sorted(final)


# --------------------------------------------------------------------------- #
# Step 6: labelling
# --------------------------------------------------------------------------- #


@dataclass
class HDBSCANResult:
    labels: np.ndarray
    probabilities: np.ndarray
    outlier_scores: np.ndarray
    condensed_tree: np.ndarray
    stability: Dict[int, float]
    selected_clusters: List[int]
    cluster_persistence: Dict[int, float]

    @property
    def n_clusters(self) -> int:
        return int(self.labels.max()) + 1 if self.labels.size and self.labels.max() >= 0 else 0

    @property
    def noise_fraction(self) -> float:
        return float(np.mean(self.labels == -1)) if self.labels.size else 0.0


class HDBSCAN:
    """HDBSCAN over a precomputed distance matrix.

    Parameters mirror the reference implementation so that the two are
    interchangeable (see :mod:`civicsignal.cluster.fusion`).
    """

    def __init__(
        self,
        min_cluster_size: int = 5,
        min_samples: Optional[int] = None,
        cluster_selection_method: str = "eom",
        allow_single_cluster: bool = False,
        cluster_selection_epsilon: float = 0.0,
    ):
        if min_cluster_size < 2:
            raise ValueError("min_cluster_size must be >= 2")
        self.min_cluster_size = int(min_cluster_size)
        self.min_samples = int(min_samples) if min_samples else int(min_cluster_size)
        self.cluster_selection_method = cluster_selection_method
        self.allow_single_cluster = allow_single_cluster
        self.cluster_selection_epsilon = float(cluster_selection_epsilon)
        self.result_: Optional[HDBSCANResult] = None

    # -- main entry point ---------------------------------------------------- #
    def fit(self, distance_matrix: np.ndarray) -> "HDBSCAN":
        D = np.asarray(distance_matrix, dtype=np.float64)
        if D.ndim != 2 or D.shape[0] != D.shape[1]:
            raise ValueError("expected a square distance matrix")
        n = D.shape[0]
        if n < self.min_cluster_size:
            self.result_ = HDBSCANResult(
                labels=np.full(n, -1, dtype=int), probabilities=np.zeros(n),
                outlier_scores=np.ones(n), condensed_tree=np.array([], dtype=CONDENSED_DTYPE),
                stability={}, selected_clusters=[], cluster_persistence={},
            )
            return self

        mr = mutual_reachability(D, self.min_samples)
        slt = single_linkage_tree(mr)
        condensed = condense_tree(slt, self.min_cluster_size)
        stability = compute_stability(condensed)
        selected = select_clusters(
            condensed, stability,
            method=self.cluster_selection_method,
            allow_single_cluster=self.allow_single_cluster,
            cluster_selection_epsilon=self.cluster_selection_epsilon,
        )
        labels, probabilities, outliers = self._label(condensed, selected, n)
        persistence = {
            idx: float(stability.get(node, 0.0)) for idx, node in enumerate(selected)
        }
        self.result_ = HDBSCANResult(
            labels=labels, probabilities=probabilities, outlier_scores=outliers,
            condensed_tree=condensed, stability=stability, selected_clusters=selected,
            cluster_persistence=persistence,
        )
        LOGGER.debug("HDBSCAN: %d clusters, %.1f%% noise",
                     self.result_.n_clusters, 100 * self.result_.noise_fraction)
        return self

    def fit_predict(self, distance_matrix: np.ndarray) -> np.ndarray:
        return self.fit(distance_matrix).result_.labels  # type: ignore[union-attr]

    # -- labelling helpers ---------------------------------------------------- #
    def _label(
        self, condensed: np.ndarray, selected: Sequence[int], n_points: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        labels = np.full(n_points, -1, dtype=int)
        probabilities = np.zeros(n_points, dtype=float)
        outliers = np.zeros(n_points, dtype=float)
        if condensed.size == 0 or not selected:
            return labels, probabilities, np.ones(n_points)

        children = _cluster_children(condensed)
        parent_of = {child: parent for parent, kids in children.items() for child in kids}
        label_of_node = {node: idx for idx, node in enumerate(selected)}

        resolved: Dict[int, int] = {}

        def selected_ancestor(node: int) -> int:
            if node in resolved:
                return resolved[node]
            chain: List[int] = []
            current: Optional[int] = node
            answer = -1
            while current is not None:
                if current in label_of_node:
                    answer = label_of_node[current]
                    break
                if current in resolved:
                    answer = resolved[current]
                    break
                chain.append(current)
                current = parent_of.get(current)
            for item in chain:
                resolved[item] = answer
            return answer

        point_rows = condensed[condensed["child_size"] == 1]
        point_lambda = np.zeros(n_points, dtype=float)
        for parent, child, lam, _size in point_rows:
            label = selected_ancestor(int(parent))
            labels[int(child)] = label
            point_lambda[int(child)] = float(lam)

        # Membership probability: how deep into the cluster the point survived.
        for label in range(len(selected)):
            member = labels == label
            if not member.any():
                continue
            finite = point_lambda[member]
            finite = finite[np.isfinite(finite)]
            lam_max = float(finite.max()) if finite.size else 0.0
            if lam_max <= 0:
                probabilities[member] = 1.0
                continue
            values = np.where(np.isfinite(point_lambda[member]), point_lambda[member], lam_max)
            probabilities[member] = np.clip(values / lam_max, 0.0, 1.0)
            # GLOSH-style: distance from the densest point of the same cluster.
            outliers[member] = 1.0 - probabilities[member]
        outliers[labels == -1] = 1.0
        return labels, probabilities, outliers
