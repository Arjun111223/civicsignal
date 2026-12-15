# -*- coding: utf-8 -*-
"""Tests for recurrence detection, temporal profiling, ranking and metrics."""
from __future__ import annotations

import unittest
from datetime import datetime, timedelta

import numpy as np

from civicsignal.analysis.anomaly import language_entropy, score_cluster_anomalies
from civicsignal.analysis.classification import (
    lexical_category,
    lexical_severity_score,
    severity_label,
)
from civicsignal.analysis.ranking import compute_persistence_index
from civicsignal.analysis.recurrence import detect_recurrence, unresolved_load
from civicsignal.analysis.temporal import profile_timeline
from civicsignal.config import RankingConfig, RecurrenceConfig
from civicsignal.evaluation.metrics import (
    cluster_majority_problem,
    match_problems,
    noise_scores,
    pair_prf,
    persistence_detection,
)
from civicsignal.schema import Complaint

BASE = datetime(2025, 3, 1, 9, 0)


def make_complaint(index: int, day: float, *, status: str = "open",
                   resolved: float | None = None, citizen: str = "C1") -> Complaint:
    return Complaint(
        complaint_id=f"T{index:04d}",
        text="Garbage has not been collected near the bus stop.",
        language="en",
        created_at=BASE + timedelta(days=day),
        latitude=18.5, longitude=73.8, ward="Ward A", reported_locality="Kothrud",
        citizen_id=citizen, status=status,
        resolved_at=BASE + timedelta(days=resolved) if resolved is not None else None,
    )


class TestRecurrence(unittest.TestCase):
    def setUp(self):
        self.config = RecurrenceConfig(grace_period_days=3.0, recurrence_window_days=45.0)

    def test_detects_a_relapse_after_a_credible_closure(self):
        complaints = [
            make_complaint(1, 0, status="resolved", resolved=5),
            make_complaint(2, 2, status="resolved", resolved=5),
            make_complaint(3, 20),  # well after the grace period, inside the window
            make_complaint(4, 22),
        ]
        report = detect_recurrence(complaints, self.config)
        self.assertTrue(report.is_recurring)
        self.assertEqual(len(report.episodes), 1)
        self.assertAlmostEqual(report.episodes[0].days_to_recur, 15.0, places=1)
        self.assertEqual(report.repeat_failure_rate, 1.0)

    def test_complaints_during_the_grace_period_are_a_false_closure(self):
        complaints = [
            make_complaint(1, 0, status="resolved", resolved=5),
            make_complaint(2, 6),  # next day: the closure was never credible
        ]
        report = detect_recurrence(complaints, self.config)
        self.assertFalse(report.is_recurring)
        self.assertEqual(report.n_false_closures, 1)
        self.assertEqual(report.false_closure_rate, 1.0)

    def test_a_return_after_the_window_is_not_a_relapse(self):
        complaints = [
            make_complaint(1, 0, status="resolved", resolved=5),
            make_complaint(2, 150),  # months later: a different incident
        ]
        report = detect_recurrence(complaints, self.config)
        self.assertFalse(report.is_recurring)
        self.assertEqual(report.n_late_returns, 1)

    def test_never_closed_has_no_episodes(self):
        report = detect_recurrence([make_complaint(i, i * 3) for i in range(6)], self.config)
        self.assertEqual(report.n_closures, 0)
        self.assertFalse(report.is_recurring)

    def test_multiple_episodes_are_counted_separately(self):
        complaints = [
            make_complaint(1, 0, status="resolved", resolved=4),
            make_complaint(2, 20, status="resolved", resolved=24),
            make_complaint(3, 40),
        ]
        report = detect_recurrence(complaints, self.config)
        self.assertEqual(len(report.episodes), 2)
        self.assertIsNotNone(report.mean_days_to_recur)

    def test_unresolved_load(self):
        complaints = [make_complaint(1, 0), make_complaint(2, 30, status="in_progress")]
        load = unresolved_load(complaints, self.config, BASE + timedelta(days=40))
        self.assertEqual(load["n_open"], 2)
        self.assertAlmostEqual(load["oldest_open_days"], 40.0, places=1)
        self.assertAlmostEqual(load["open_days_total"], 50.0, places=1)
        self.assertEqual(load["n_stale"], 1)


class TestTemporal(unittest.TestCase):
    def test_chronic_is_more_active_than_episodic_over_the_same_span(self):
        config = RecurrenceConfig()
        chronic = profile_timeline(
            [BASE + timedelta(days=d) for d in range(0, 120, 4)], config
        )
        # Same 120-day span, but two short bursts with four months of silence.
        episodic = profile_timeline(
            [BASE + timedelta(days=d) for d in (0, 1, 2, 3, 113, 114, 115, 116)], config
        )
        self.assertAlmostEqual(chronic.span_days, episodic.span_days, delta=1.5)
        self.assertGreater(chronic.active_week_fraction, episodic.active_week_fraction)
        self.assertLess(chronic.inter_arrival_days, episodic.inter_arrival_days)

    def test_a_one_off_burst_has_a_short_span(self):
        profile = profile_timeline(
            [BASE + timedelta(days=d) for d in (0, 0.5, 1, 1.2, 2)], RecurrenceConfig()
        )
        self.assertLess(profile.span_days, 7.0)
        self.assertEqual(profile.burst_count, 0)

    def test_trend_slope_sign(self):
        config = RecurrenceConfig()
        rising = []
        for week in range(10):
            rising.extend([BASE + timedelta(days=week * 7 + i * 0.1) for i in range(week + 1)])
        self.assertGreater(profile_timeline(rising, config).trend_slope, 0.0)
        falling = []
        for week in range(10):
            falling.extend(
                [BASE + timedelta(days=week * 7 + i * 0.1) for i in range(10 - week)]
            )
        self.assertLess(profile_timeline(falling, config).trend_slope, 0.0)

    def test_single_event(self):
        profile = profile_timeline([BASE], RecurrenceConfig())
        self.assertEqual(profile.n_events, 1)
        self.assertEqual(profile.burst_count, 0)


class TestClassification(unittest.TestCase):
    def test_lexical_category_across_languages(self):
        for text in ("There are deep potholes on the road",
                     "सड़क पर गहरे गड्ढे हैं",
                     "रस्त्यावर मोठे खड्डे आहेत"):
            self.assertEqual(lexical_category(text)[0], "road_pothole")

    def test_severity_rises_with_stated_harm(self):
        plain = lexical_severity_score("Garbage is not collected", category="garbage_collection")
        severe = lexical_severity_score(
            "Garbage is not collected, dengue cases reported, school children pass here, urgent",
            category="garbage_collection",
        )
        self.assertGreater(severe, plain)
        self.assertIn(severity_label(severe), ("high", "critical"))

    def test_severity_bands_are_ordered(self):
        self.assertEqual(severity_label(0.1), "low")
        self.assertEqual(severity_label(0.45), "moderate")
        self.assertEqual(severity_label(0.65), "high")
        self.assertEqual(severity_label(0.95), "critical")


class TestRanking(unittest.TestCase):
    def _score(self, **overrides):
        base = dict(
            size=10, distinct_citizens=6, active_week_fraction=0.5, span_days=60,
            n_episodes=0, repeat_failure_rate=0.0, false_closure_rate=0.0,
            citizen_recurrence_mentions=0, open_days_total=50, oldest_open_days=10,
            stale_fraction=0.0, severity_score=0.5, radius_m=120, trend_slope=0.0,
            recency_days=2, config=RankingConfig(),
        )
        base.update(overrides)
        return compute_persistence_index(**base)

    def test_bounded(self):
        self.assertTrue(0.0 <= self._score().total <= 1.0)

    def test_repeat_failure_raises_the_score(self):
        quiet = self._score()
        relapsing = self._score(n_episodes=4, repeat_failure_rate=1.0,
                                citizen_recurrence_mentions=9)
        self.assertGreater(relapsing.total, quiet.total)

    def test_going_quiet_discounts_the_trend(self):
        fresh = self._score(trend_slope=0.6, recency_days=1)
        stale = self._score(trend_slope=0.6, recency_days=120)
        self.assertGreater(fresh.components["trend"], stale.components["trend"])

    def test_weights_are_normalised(self):
        score = self._score()
        self.assertAlmostEqual(sum(score.weights.values()), 1.0, places=9)

    def test_top_drivers_are_sorted(self):
        drivers = self._score(n_episodes=5, repeat_failure_rate=1.0).top_drivers(3)
        self.assertEqual(len(drivers), 3)
        self.assertGreaterEqual(drivers[0][1], drivers[-1][1])


class TestAnomaly(unittest.TestCase):
    def test_language_entropy(self):
        self.assertAlmostEqual(language_entropy({"en": 1}), 0.0, places=9)
        self.assertAlmostEqual(language_entropy({"en": 5, "hi": 5}), 1.0, places=9)
        self.assertGreater(language_entropy({"en": 3, "hi": 3, "mr": 3}), 1.5)

    def test_scores_are_normalised(self):
        records = [
            {"size": 10 + i, "span_days": 30, "burst_count": 1, "trend_slope": 0.0,
             "repeat_failure_rate": 0.1, "radius_m": 100, "language_entropy": 1.0}
            for i in range(12)
        ]
        records.append({"size": 500, "span_days": 300, "burst_count": 20,
                        "trend_slope": 5.0, "repeat_failure_rate": 1.0,
                        "radius_m": 4000, "language_entropy": 0.0})
        out = score_cluster_anomalies(records)
        scores = out["scores"]
        self.assertTrue(all(0.0 <= s <= 1.0 for s in scores))
        self.assertEqual(int(np.argmax(scores)), len(records) - 1)


class TestMetrics(unittest.TestCase):
    def test_pair_metrics_on_a_perfect_prediction(self):
        truth = np.array([0, 0, 1, 1, -1])
        scores = pair_prf(truth, truth.copy())
        self.assertAlmostEqual(scores["pair_f1"], 1.0, places=9)

    def test_merging_costs_precision(self):
        truth = np.array([0, 0, 1, 1])
        merged = np.array([0, 0, 0, 0])
        scores = pair_prf(truth, merged)
        self.assertAlmostEqual(scores["pair_recall"], 1.0, places=9)
        self.assertLess(scores["pair_precision"], 1.0)

    def test_noise_scores(self):
        truth = np.array([-1, -1, 0, 0])
        predicted = np.array([-1, 0, 0, 0])
        scores = noise_scores(truth, predicted)
        self.assertAlmostEqual(scores["noise_recall"], 0.5, places=9)
        self.assertAlmostEqual(scores["noise_precision"], 1.0, places=9)

    def test_fragmentation_and_merging(self):
        truth = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        fragmented = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        matching = match_problems(truth, fragmented)
        self.assertAlmostEqual(matching.fragmentation, 2.0, places=9)
        self.assertAlmostEqual(matching.merging, 1.0, places=9)

    def test_cluster_majority(self):
        truth = np.array([0, 0, 0, 1])
        predicted = np.array([0, 0, 0, 0])
        problem, purity, coverage = cluster_majority_problem(truth, predicted, 0)
        self.assertEqual(problem, 0)
        self.assertAlmostEqual(purity, 0.75, places=9)
        self.assertAlmostEqual(coverage, 1.0, places=9)

    def test_persistence_detection_rewards_the_right_flag(self):
        truth = np.array([0] * 6 + [1] * 6)
        predicted = np.array([0] * 6 + [1] * 6)
        scores = persistence_detection(
            truth, predicted,
            gt_persistent_by_label={0: True, 1: False},
            predicted_persistent_by_cluster={0: True, 1: False},
        )
        self.assertAlmostEqual(scores["persistence_precision"], 1.0, places=9)
        self.assertAlmostEqual(scores["persistence_recall"], 1.0, places=9)

    def test_persistence_detection_punishes_a_wrong_flag(self):
        truth = np.array([0] * 6 + [1] * 6)
        predicted = np.array([0] * 6 + [1] * 6)
        scores = persistence_detection(
            truth, predicted,
            gt_persistent_by_label={0: True, 1: False},
            predicted_persistent_by_cluster={0: False, 1: True},
        )
        self.assertAlmostEqual(scores["persistence_precision"], 0.0, places=9)
        self.assertAlmostEqual(scores["persistence_recall"], 0.0, places=9)


if __name__ == "__main__":
    unittest.main()
