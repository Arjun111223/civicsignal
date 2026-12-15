# -*- coding: utf-8 -*-
"""Tests for normalisation, language identification, the lexicon and NER."""
from __future__ import annotations

import unittest

from civicsignal.text.language import detect_language, devanagari_share
from civicsignal.text.lexicon import CONCEPT_SALIENCE, extract_concepts
from civicsignal.text.ner import CivicNER, parse_duration_days
from civicsignal.text.normalize import normalize_text, tokenize


class TestNormalize(unittest.TestCase):
    def test_strips_contact_details_and_noise(self):
        raw = "Garbage!!!   not collected   call me on +91 98765 43210 www.pmc.gov.in"
        out = normalize_text(raw)
        self.assertNotIn("98765", out)
        self.assertNotIn("www.", out)
        self.assertNotIn("!!!", out)
        self.assertIn("Garbage", out)

    def test_devanagari_digits_and_danda(self):
        out = normalize_text("३ दिन से कचरा नहीं उठाया।")
        self.assertIn("3", out)
        self.assertNotIn("।", out)

    def test_tokenizer_splits_scripts(self):
        tokens = tokenize("कचरा garbage 5")
        self.assertEqual(tokens, ["कचरा", "garbage", "5"])


class TestLanguageId(unittest.TestCase):
    def test_three_languages(self):
        self.assertEqual(detect_language("Garbage has not been collected here."), "en")
        self.assertEqual(detect_language("कचरा नहीं उठाया गया है।"), "hi")
        self.assertEqual(detect_language("कचरा उचलला नाही."), "mr")

    def test_marathi_and_hindi_are_separated(self):
        # Same meaning, differing only in the grammatical words.
        self.assertEqual(detect_language("पाणी येत नाही, कृपया लक्ष द्यावे"), "mr")
        self.assertEqual(detect_language("पानी नहीं आ रहा है, कृपया ध्यान दें"), "hi")

    def test_script_share(self):
        self.assertGreater(devanagari_share("कचरा"), 0.9)
        self.assertEqual(devanagari_share("garbage"), 0.0)


class TestLexicon(unittest.TestCase):
    def test_cross_lingual_concepts_agree(self):
        english = set(extract_concepts("Garbage has not been collected for three days"))
        hindi = set(extract_concepts("कचरा नहीं उठाया गया"))
        marathi = set(extract_concepts("कचरा उचलला नाही"))
        self.assertIn("garbage", english & hindi & marathi)
        self.assertIn("not_collected", english & hindi & marathi)

    def test_longest_match_wins(self):
        concepts = extract_concepts("there is no water in the taps")
        self.assertIn("no_water", concepts)

    def test_topical_concepts_outrank_modifiers(self):
        self.assertGreater(CONCEPT_SALIENCE["pothole"], CONCEPT_SALIENCE["urgent"])
        self.assertGreater(CONCEPT_SALIENCE["sewage"], CONCEPT_SALIENCE["duration"])


class TestDuration(unittest.TestCase):
    def test_english(self):
        self.assertEqual(parse_duration_days("for the last 3 days"), 3.0)
        self.assertEqual(parse_duration_days("two weeks now"), 14.0)
        self.assertEqual(parse_duration_days("since a fortnight"), 14.0)

    def test_hindi_and_marathi_inflections(self):
        self.assertEqual(parse_duration_days("पिछले 5 दिनों से"), 5.0)
        self.assertEqual(parse_duration_days("गेल्या दोन आठवड्यांपासून"), 14.0)
        self.assertEqual(parse_duration_days("तीन महिन्यांपासून"), 90.0)

    def test_absent(self):
        self.assertIsNone(parse_duration_days("garbage is not collected"))


class TestNER(unittest.TestCase):
    def setUp(self):
        self.ner = CivicNER()

    def test_extracts_locality_landmark_and_duration(self):
        entities = self.ner.extract(
            "For the last 4 days, garbage has not been collected near the bus stop in Kothrud."
        )
        self.assertIn("Kothrud", entities.locality)
        self.assertIn("near the bus stop", entities.landmark)
        self.assertEqual(entities.duration_days, 4.0)
        self.assertIn("garbage", entities.concepts)

    def test_devanagari_locality_alias_resolves(self):
        entities = self.ner.extract("कोथरूड मध्ये कचरा उचलला नाही.")
        self.assertIn("Kothrud", entities.locality)

    def test_recurrence_cues_detected(self):
        entities = self.ner.extract(
            "The same issue is back once more and no action has been taken."
        )
        self.assertTrue(entities.mentions_recurrence)

    def test_no_false_recurrence(self):
        entities = self.ner.extract("A street light near the temple is not working.")
        self.assertFalse(entities.mentions_recurrence)


if __name__ == "__main__":
    unittest.main()
