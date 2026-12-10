"""Hand-calculated metric examples, with no scientific data or API calls."""

import unittest
from scripts.score import (
    compare, human_summary, repeated_robustness, score, summarize, usage,
)


class MetricTests(unittest.TestCase):
    def test_confusion_and_evidence_counts(self):
        gold = [
            {"verdict": "warranted", "supporting_eids": ["a", "b"]},
            {"verdict": "insufficient", "supporting_eids": []},
        ]
        answers = [
            {"verdict": "warranted", "predicted_eids": ["a", "c"]},
            {"verdict": "warranted", "predicted_eids": []},
        ]
        result = score(list(zip(gold, answers)))
        self.assertEqual(result["accuracy"], .5)
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)
        for metric in ("evidence_precision", "evidence_recall", "evidence_f1"):
            self.assertEqual(result[metric], .5)
        self.assertEqual(result["classes"]["insufficient"]["recall"], 0)

    def test_compare_papers_and_missing_claims(self):
        gold = {"a": {"verdict": "warranted", "supporting_eids": []}}
        answers = {"a": {"verdict": "warranted", "predicted_eids": []}}
        inputs = {"a": {"paper_id": "p"}}
        self.assertEqual(compare(gold, answers, inputs)["papers"]["p"]["n"], 1)
        with self.assertRaises(ValueError):
            compare(gold, {}, inputs)

    def test_repeated_invariance_and_sample_std(self):
        gold = {"a": {"verdict": "warranted", "supporting_eids": ["b"]}}
        first = {i: {"verdict": "warranted", "predicted_eids": ["b"]}
                 for i in ["a", "v"]}
        third = {**first, "v": {"verdict": "insufficient",
                                "predicted_eids": []}}
        manifest = [{"source_instance_id": "a", "variant_instance_id": "v",
                     "transformation": "article_format"}]
        result = repeated_robustness(gold, [first, first, third], manifest)
        after = result["summary"]["article_format"]["after"]["accuracy"]
        self.assertAlmostEqual(after["mean"], 2 / 3)
        self.assertAlmostEqual(after["std"], 1 / 3 ** .5)
        self.assertEqual(result["between_runs"]["original"]
                         ["unanimous_evidence"], 1)
        self.assertEqual(result["between_runs"]["all"]
                         ["unanimous_evidence"], .5)
        with self.assertRaises(ValueError):
            repeated_robustness(gold, [first, {}], manifest)
        self.assertEqual(summarize([1])["std"], 0)
        missing_class = summarize([{}, {"contradicted": {"support": 0}}, {}])
        self.assertEqual(missing_class["contradicted"]["support"]["mean"], 0)

    def test_usage_does_not_double_count_final(self):
        events = [
            {"event": "llm_call", "cost_usd": .2, "latency_seconds": 1,
             "attempts": [{}, {}], "response": {"provider": "test"}},
            {"event": "llm_call", "cost_usd": None},
            {"event": "final", "cost_usd": .2},
        ]
        result = usage(events)
        self.assertEqual(result["known_usd"], .2)
        self.assertEqual(result["missing_cost"], 1)
        self.assertEqual(result["http_attempts"], 3)
        self.assertEqual(result["calls"], 2)

    def test_human_changes_and_missing_time(self):
        raw = {"a": {"verdict": "warranted", "predicted_eids": ["b"],
                     "rationale_short": "Evidence"}}
        corrected = {"a": {"verdict": "insufficient", "supporting_eids": [],
                           "rationale": "Missing", "human_minutes": None}}
        result = human_summary(raw, corrected)
        self.assertEqual(result["changed_instances"], 1)
        self.assertEqual(result["changed_fields"], {
            "verdict": 1, "evidence": 1, "rationale": 1})
        self.assertEqual(result["time_missing_records"], 1)
        self.assertIsNone(result["mean_known_human_minutes"])
        with self.assertRaises(ValueError):
            human_summary(raw, {})


if __name__ == "__main__":
    unittest.main()
