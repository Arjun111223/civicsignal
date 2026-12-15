# -*- coding: utf-8 -*-
"""Tests for the HDBSCAN implementation, geo helpers and the fused metric."""
from __future__ import annotations

import unittest
from datetime import datetime, timedelta

import numpy as np
from scipy.spatial.distance import cdist

from civicsignal.cluster.fusion import build_fused_distance, days_since_epoch
from civicsignal.cluster.geo import centroid, haversine_km, spread_metrics
from civicsignal.cluster.hdbscan_impl import (
    HDBSCAN,
    compute_stability,
    condense_tree,
    mutual_reachability,
    single_linkage_tree,
)
from civicsignal.config import ClusterConfig


class TestGeo(unittest.TestCase):
    def test_known_distance(self):
        # Pune (18.5204, 73.8567) to Mumbai (19.0760, 72.8777): ~120 km.
        km = float(haversine_km(18.5204, 73.8567, 19.0760, 72.8777))
        self.assertTrue(115 < km < 125, km)

    def test_zero_distance(self):
        self.assertAlmostEqual(float(haversine_km(18.5, 73.8, 18.5, 73.8)), 0.0, places=9)

    def test_centroid_and_spread(self):
        lats = [18.50, 18.51, 18.50]
        lons = [73.80, 73.80, 73.81]
        clat, clon = centroid(lats, lons)
        self.assertTrue(18.49 < clat < 18.52)
        metrics = spread_metrics(lats, lons)
        self.assertGreater(metrics["max_extent_m"], 0.0)
        self.assertLess(metrics["max_extent_m"], 2000.0)


class TestHDBSCANInternals(unittest.TestCase):
    def test_mutual_reachability_never_shrinks_distances(self):
        rng = np.random.default_rng(0)
        points = rng.normal(size=(30, 2))
        D = cdist(points, points)
        mr = mutual_reachability(D, min_samples=3)
        self.assertTrue(np.all(mr >= D - 1e-12))
        self.assertTrue(np.allclose(mr, mr.T))
        self.assertTrue(np.allclose(np.diag(mr), 0.0))

    def test_condensed_tree_keeps_every_point(self):
        rng = np.random.default_rng(1)
        points = np.vstack([rng.normal(0, 0.3, (40, 2)), rng.normal(5, 0.3, (40, 2))])
        D = cdist(points, points)
        tree = condense_tree(single_linkage_tree(mutual_reachability(D, 4)), 5)
        leaves = tree[tree["child_size"] == 1]["child"]
        self.assertEqual(sorted(leaves.tolist()), list(range(80)))

    def test_stability_is_non_negative(self):
        rng = np.random.default_rng(2)
        points = np.vstack([rng.normal(0, 0.3, (30, 2)), rng.normal(4, 0.3, (30, 2))])
        D = cdist(points, points)
        tree = condense_tree(single_linkage_tree(mutual_reachability(D, 4)), 5)
        for value in compute_stability(tree).values():
            self.assertGreaterEqual(value, -1e-9)


class TestHDBSCANBehaviour(unittest.TestCase):
    def _three_blobs(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        blobs = [rng.normal(centre, 0.35, (45, 2)) for centre in ([0, 0], [6, 0], [0, 6])]
        points = np.vstack(blobs + [rng.uniform(-3, 9, (15, 2))])
        truth = np.concatenate([np.full(45, i) for i in range(3)] + [np.full(15, -1)])
        return points, truth

    def test_recovers_blobs(self):
        points, truth = self._three_blobs()
        labels = HDBSCAN(min_cluster_size=10, min_samples=5).fit_predict(cdist(points, points))
        self.assertEqual(labels.max() + 1, 3)
        for cluster in range(3):
            members = truth[labels == cluster]
            dominant = np.bincount(members[members >= 0]).argmax()
            self.assertGreater(np.mean(members == dominant), 0.85)

    def test_agrees_with_sklearn_reference(self):
        try:
            from sklearn.cluster import HDBSCAN as Reference
        except ImportError:  # pragma: no cover
            self.skipTest("scikit-learn HDBSCAN unavailable")
        from sklearn.metrics import adjusted_rand_score

        points, _ = self._three_blobs(seed=3)
        D = cdist(points, points)
        mine = HDBSCAN(min_cluster_size=10, min_samples=5).fit_predict(D)
        theirs = Reference(min_cluster_size=10, min_samples=5, metric="precomputed",
                           copy=True).fit_predict(D)
        self.assertGreater(adjusted_rand_score(mine, theirs), 0.85)

    def test_probabilities_and_outliers_are_bounded(self):
        points, _ = self._three_blobs(seed=4)
        model = HDBSCAN(min_cluster_size=10, min_samples=5).fit(cdist(points, points))
        result = model.result_
        self.assertTrue(np.all((result.probabilities >= 0) & (result.probabilities <= 1)))
        self.assertTrue(np.all((result.outlier_scores >= 0) & (result.outlier_scores <= 1)))
        self.assertTrue(np.all(result.outlier_scores[result.labels == -1] == 1.0))

    def test_too_few_points_is_all_noise(self):
        D = cdist(np.zeros((3, 2)), np.zeros((3, 2)))
        labels = HDBSCAN(min_cluster_size=5).fit_predict(D)
        self.assertTrue(np.all(labels == -1))


class TestFusedDistance(unittest.TestCase):
    def setUp(self):
        self.embeddings = np.asarray(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32
        )
        self.lats = [18.5000, 18.5005, 18.5000]
        self.lons = [73.8000, 73.8000, 73.8000]
        base = datetime(2025, 3, 1)
        self.times = [base, base + timedelta(days=1), base]

    def test_identical_text_and_place_is_near_zero(self):
        config = ClusterConfig(beta_geo=0.9, gamma_time=0.1, time_gate_days=60)
        fused = build_fused_distance(
            self.embeddings, self.lats, self.lons,
            days_since_epoch(self.times), config,
        ).fused
        self.assertLess(fused[0, 1], 0.1)
        self.assertGreater(fused[0, 2], fused[0, 1])

    def test_geo_gate_is_absolute(self):
        config = ClusterConfig(beta_geo=0.01, geo_gate_km=1.0)
        far_lats = [18.50, 19.50, 18.50]
        fused = build_fused_distance(
            self.embeddings, far_lats, self.lons, [0.0, 0.0, 0.0], config
        ).fused
        # Identical wording, but 111 km apart: the gate must still separate them.
        self.assertEqual(fused[0, 1], 1.0)

    def test_time_gate_is_absolute(self):
        config = ClusterConfig(beta_geo=0.9, gamma_time=0.0, time_gate_days=30.0)
        base = datetime(2025, 3, 1)
        times = [base, base + timedelta(days=200), base]
        fused = build_fused_distance(
            self.embeddings, self.lats, self.lons, days_since_epoch(times), config
        ).fused
        self.assertEqual(fused[0, 1], 1.0)

    def test_weights_must_not_all_be_zero(self):
        config = ClusterConfig(alpha_semantic=0.0, beta_geo=0.0, gamma_time=0.0)
        with self.assertRaises(ValueError):
            build_fused_distance(self.embeddings, self.lats, self.lons, [0, 0, 0], config)

    def test_matrix_is_a_valid_distance(self):
        config = ClusterConfig()
        fused = build_fused_distance(
            self.embeddings, self.lats, self.lons, days_since_epoch(self.times), config
        ).fused
        self.assertTrue(np.allclose(fused, fused.T))
        self.assertTrue(np.allclose(np.diag(fused), 0.0))
        self.assertTrue(np.all((fused >= 0.0) & (fused <= 1.0)))


if __name__ == "__main__":
    unittest.main()
