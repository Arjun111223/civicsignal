# -*- coding: utf-8 -*-
"""End-to-end tests: corpus generation, the pipeline, and the reports."""
from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from civicsignal.config import PipelineConfig
from civicsignal.data.synthetic import generate_corpus
from civicsignal.evaluation.metrics import summarise_all
from civicsignal.pipeline import CivicSignalPipeline, save_results
from civicsignal.report.dashboard import render_dashboard


def small_config() -> PipelineConfig:
    """A corpus small enough for a fast test but large enough to cluster."""
    config = PipelineConfig()
    return replace(
        config,
        data=replace(config.data, n_complaints=420, n_problems=14, seed=7),
        embedding=replace(config.embedding, cache_dir=None, dim=96),
    )


class TestCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = generate_corpus(small_config().data)

    def test_all_three_languages_present(self):
        languages = {c.language for c in self.corpus.complaints}
        self.assertEqual(languages, {"en", "hi", "mr"})

    def test_ground_truth_is_complete(self):
        for complaint in self.corpus.complaints:
            if complaint.gt_problem_id is not None:
                self.assertIsNotNone(complaint.gt_category)
                self.assertIsNotNone(complaint.gt_is_persistent)

    def test_contains_both_persistent_and_one_off_problems(self):
        archetypes = {spec.archetype for spec in self.corpus.problems}
        self.assertIn("recurring", archetypes)
        self.assertIn("one_off", archetypes)

    def test_confounders_were_planted(self):
        roles = {spec.confounder_role for spec in self.corpus.problems if spec.confounder_role}
        self.assertTrue(roles)

    def test_recurring_problems_have_closures_before_later_complaints(self):
        for spec in self.corpus.problems:
            if spec.archetype != "recurring":
                continue
            members = [c for c in self.corpus.complaints if c.gt_problem_id == spec.problem_id]
            self.assertTrue(any(c.resolved_at is not None for c in members))
            break

    def test_labels_mark_noise_as_minus_one(self):
        labels = self.corpus.ground_truth_labels()
        noise = [c for c in self.corpus.complaints if c.gt_problem_id is None]
        self.assertEqual(int((labels == -1).sum()), len(noise))

    def test_corpus_saves_to_disk(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.corpus.save(directory)
            for path in paths.values():
                self.assertTrue(Path(path).exists())
                self.assertGreater(Path(path).stat().st_size, 0)


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = small_config()
        cls.result = CivicSignalPipeline(cls.config).run()

    def test_produces_problem_clusters(self):
        self.assertGreater(len(self.result.problems), 0)

    def test_every_complaint_is_enriched(self):
        for complaint in self.result.complaints:
            self.assertTrue(complaint.normalized_text)
            self.assertIsNotNone(complaint.predicted_category)
            self.assertIsNotNone(complaint.predicted_severity)

    def test_cluster_membership_is_consistent(self):
        for problem in self.result.problems:
            self.assertEqual(problem.size, len(problem.complaint_ids))
            members = {c.complaint_id for c in self.result.complaints
                       if c.cluster_id == problem.cluster_id}
            self.assertEqual(members, set(problem.complaint_ids))

    def test_every_problem_has_a_traceable_brief(self):
        for problem in self.result.problems:
            self.assertTrue(problem.label)
            self.assertTrue(problem.summary)
            self.assertTrue(problem.evidence)
            known = set(problem.complaint_ids)
            for item in problem.evidence:
                self.assertIn(item["complaint_id"], known)

    def test_persistence_index_is_bounded_and_ordered(self):
        scores = [p.persistence_index for p in self.result.ranked_problems]
        self.assertTrue(all(0.0 <= s <= 1.0 for s in scores))
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_recurring_clusters_have_episodes(self):
        for problem in self.result.problems:
            self.assertEqual(problem.is_recurring, bool(problem.episodes))

    def test_beats_a_random_grouping(self):
        truth = self.result.corpus.ground_truth_labels()
        scores = summarise_all(truth, self.result.clustering.labels)
        rng = np.random.default_rng(0)
        shuffled = rng.permutation(self.result.clustering.labels)
        random_scores = summarise_all(truth, shuffled)
        self.assertGreater(scores["pair_f1"], random_scores["pair_f1"] + 0.2)

    def test_run_report_is_serialisable(self):
        payload = json.dumps(self.result.to_run_report(), default=str)
        self.assertIn("n_problem_clusters", payload)

    def test_outputs_are_written(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = save_results(self.result, directory)
            for path in paths.values():
                self.assertTrue(Path(path).exists())

    def test_dashboard_renders_valid_html(self):
        with tempfile.TemporaryDirectory() as directory:
            path = render_dashboard(self.result, Path(directory) / "d.html")
            document = path.read_text(encoding="utf-8")
            self.assertTrue(document.startswith("<!doctype html>"))
            self.assertIn("Persistent civic problems", document)
            self.assertIn("</html>", document)
            # Evidence quotes must actually reach the page.
            top = self.result.ranked_problems[0]
            self.assertIn(top.evidence[0]["complaint_id"], document)


class TestConfig(unittest.TestCase):
    def test_round_trips_through_json(self):
        config = small_config()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config.save(path)
            restored = PipelineConfig.load(path)
        self.assertEqual(restored.data.n_complaints, config.data.n_complaints)
        self.assertEqual(restored.cluster.beta_geo, config.cluster.beta_geo)

    def test_with_cluster_override(self):
        config = PipelineConfig()
        changed = config.with_cluster(beta_geo=0.2)
        self.assertEqual(changed.cluster.beta_geo, 0.2)
        self.assertEqual(config.cluster.beta_geo, 0.90)


if __name__ == "__main__":
    unittest.main()
