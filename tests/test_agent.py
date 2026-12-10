"""Synthetic, offline checks: no real articles, labels or paid requests."""

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from jsonschema import ValidationError

import run
from src import agent, baseline


PREDICTION = {
    "verdict": "warranted", "confidence": 0.8,
    "predicted_eids": ["b1"], "issue_tags": [],
    "rationale_short": "The experiment reports 82% accuracy.",
}
ANALYSIS = {name: [] for name in agent.ANALYSIS_FIELDS}


def review(action="accept", prediction=None, queries=None):
    return {"action": action, "reason": "Checked reported values.",
            "queries": queries or [],
            "prediction": copy.deepcopy(prediction or PREDICTION)}


def api_response(answer, finish_reason="stop"):
    response = Mock(status_code=200)
    response.json.return_value = {
        "choices": [{"finish_reason": finish_reason,
                     "message": {"content": json.dumps(answer)}}],
        "usage": {
            "prompt_tokens": 100, "completion_tokens": 30,
            "completion_tokens_details": {"reasoning_tokens": 20},
            "cost": 0.003,
            "cost_details": {"upstream_inference_prompt_cost": 0.001,
                             "upstream_inference_completions_cost": 0.002},
        },
    }
    return response


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        shutil.copytree(baseline.PROJECT_ROOT / "schemas",
                        self.root / "schemas")
        self.blocks = [
            {"bid": "b1", "kind": "text", "text": "Accuracy is 82%."},
            {"bid": "b2", "kind": "text", "text": "Limitations on dataset B."},
            {"bid": "b3", "kind": "table", "label": "Table 2",
             "text": "Model | accuracy\nZ | 82\nR | 83"},
        ]
        self.article = {"paper_id": "synthetic", "title": "Test",
                        "blocks": self.blocks}
        self.path = self.root / "paper.json"
        self.path.write_text(json.dumps(self.article))
        for target in (agent, baseline):
            patcher = patch.object(target, "PROJECT_ROOT", self.root)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.dict("os.environ", {"OPENROUTER_API_KEY": "fake-key"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.http = patch.object(baseline.requests, "post").start()
        self.addCleanup(patch.stopall)
        agent.build_index.cache_clear()

    def events(self):
        return [json.loads(line) for line in
                (self.root / "logs/agent.jsonl").read_text().splitlines()]

    def run_agent(self, answers, **options):
        self.http.side_effect = [api_response(answer) for answer in answers]
        return agent.run_agent(self.path, "Accuracy is 82%.", hybrid=False,
                               **options)

    def test_current_claim_metadata_reaches_analysis(self):
        metadata = {
            "text": "Accuracy is 82%.",
            "claim_type": "comparative_performance",
            "source_location": "Table 2",
        }
        inputs_dir = self.root / "data/submission"
        inputs_dir.mkdir(parents=True)
        (inputs_dir / "inputs.jsonl").write_text("invalid legacy input")
        self.run_agent([ANALYSIS, PREDICTION, review()],
                       claim_metadata=metadata)
        payload = self.http.call_args_list[0].kwargs["json"]
        sent_claim = json.loads(payload["messages"][1]["content"])["claim"]
        self.assertEqual(sent_claim, metadata)

    def test_accept_and_actual_cost_with_reasoning(self):
        result = self.run_agent([ANALYSIS, PREDICTION, review()])
        self.assertEqual(self.http.call_count, 3)
        self.assertEqual(result["spent"], (0.003, 0.006))
        final = self.events()[-1]
        self.assertAlmostEqual(final["cost_usd"], 0.009)
        self.assertEqual(final["reasoning_tokens"], 60)
        self.assertEqual(final["output_tokens"], 90)
        payload = self.http.call_args_list[0].kwargs["json"]
        analysis_payload = json.loads(payload["messages"][1]["content"])
        self.assertEqual(analysis_payload["claim"]["text"], "Accuracy is 82%.")
        self.assertEqual(payload["max_tokens"], 16384)
        self.assertNotIn("fake-key", json.dumps(self.events()))

    def test_revise(self):
        corrected = {**PREDICTION, "verdict": "overclaimed"}
        result = self.run_agent([ANALYSIS, PREDICTION,
                                 review("revise", corrected)])
        self.assertEqual(result["verdict"], "overclaimed")
        self.assertEqual(self.events()[-1]["stop_reason"], "revise")

    def test_adaptive_search_preserves_blocks(self):
        second = {**PREDICTION, "predicted_eids": ["b1", "b2"]}
        with patch.object(agent, "retrieve", side_effect=[
            ([self.blocks[0]], {}), ([self.blocks[1]], {}),
        ]) as retrieval:
            self.run_agent([
                ANALYSIS, PREDICTION,
                review("search_again", queries=["limitations"]),
                second, review(prediction=second),
            ], top_blocks=1)
        self.assertEqual(self.http.call_count, 5)
        self.assertIn("Accuracy is 82%.", retrieval.call_args.args[1])
        context = [event for event in self.events()
                   if event["event"] == "retrieval"][-1]["blocks"]
        self.assertEqual([block["bid"] for block in context], ["b1", "b2"])

    def test_search_limit_and_no_automatic_insufficient(self):
        answers = [ANALYSIS]
        answers += [PREDICTION, review("search_again", queries=["more"])] * 3
        with patch.object(agent, "retrieve", side_effect=[
            ([block], {}) for block in
            [self.blocks[0], self.blocks[1], self.blocks[2],
             self.blocks[1]]
        ]):
            result = self.run_agent(answers, top_blocks=1)
        self.assertEqual(self.http.call_count, 7)
        self.assertEqual(result["verdict"], "warranted")
        self.assertEqual(self.events()[-1]["stop_reason"],
                         "search_limit_reached")

    def test_no_new_evidence_stops_without_duplicate_call(self):
        with patch.object(agent, "retrieve", return_value=(
            [self.blocks[0]], {},
        )):
            self.run_agent([ANALYSIS, PREDICTION,
                            review("search_again", queries=["accuracy"])])
        self.assertEqual(self.http.call_count, 3)
        self.assertEqual(self.events()[-1]["stop_reason"],
                         "no_new_evidence_within_budget")

    def test_verification_only_ablation(self):
        self.run_agent([PREDICTION], analyze_claim=False, self_check=False)
        self.assertEqual(self.http.call_count, 1)

    def test_existing_but_unseen_evidence_is_rejected(self):
        invalid = {**PREDICTION, "predicted_eids": ["b2"]}
        with patch.object(agent, "retrieve", return_value=(
            [self.blocks[0]], {}
        )), self.assertRaises(ValueError):
            self.run_agent([ANALYSIS, invalid])
        self.assertEqual(self.events()[-1]["event"], "failure")
        self.assertEqual(self.events()[-1]["llm_calls"], 2)

    def test_invalid_prediction_fields(self):
        for change in ({"confidence": 1.5}, {"issue_tags": ["invented"]},
                       {"verdict": "abstain"}, {"unexpected": True}):
            with self.subTest(change=change), self.assertRaises(
                ValidationError
            ):
                baseline.validate_prediction({**PREDICTION, **change},
                                             self.blocks)

    def test_failed_response_cost_is_logged(self):
        self.http.side_effect = [api_response(ANALYSIS),
                                 api_response({}, finish_reason="length")]
        with self.assertRaises(ValueError):
            agent.run_agent(self.path, "Accuracy is 82%.", hybrid=False)
        final = self.events()[-1]
        self.assertEqual(final["stop_reason"], "technical_error")
        self.assertEqual(final["llm_calls"], 2)
        self.assertAlmostEqual(final["cost_usd"], 0.006)
        self.assertNotIn("prediction", final)

    def test_unknown_cost_not_zero(self):
        response = api_response(ANALYSIS)
        response.json.return_value["usage"] = {}
        self.http.return_value = response
        with self.assertRaises(ValueError):
            agent.run_agent(self.path, "Accuracy is 82%.", hybrid=False)
        self.assertIsNone(self.events()[-1]["cost_usd"])
        self.assertEqual(self.events()[-1]["unknown_cost_calls"], 1)

    def test_accept_cannot_silently_change_verdict(self):
        changed = {**PREDICTION, "verdict": "overclaimed"}
        with self.assertRaises(ValueError):
            self.run_agent([ANALYSIS, PREDICTION,
                            review("accept", changed)])

    def test_context_limit_stops_before_api_call(self):
        with patch.object(agent, "MAX_INPUT_BYTES", 10):
            with self.assertRaises(ValueError):
                self.run_agent([ANALYSIS])
        self.http.assert_not_called()
        self.assertEqual(self.events()[-1]["llm_calls"], 0)

    def test_index_reused(self):
        stats = self.path.stat()
        first = agent.build_index(str(self.path), stats.st_mtime_ns,
                                  stats.st_size, False)
        second = agent.build_index(str(self.path), stats.st_mtime_ns,
                                   stats.st_size, False)
        self.assertIs(first, second)
        self.assertEqual(len(first["blocks"]), 3)

    def test_hybrid_rrf_uses_semantic_and_lexical_rankings(self):
        stats = self.path.stat()
        index = agent.build_index(str(self.path), stats.st_mtime_ns,
                                  stats.st_size, False)
        index.update(embeddings=np.array([[0., 1.], [1., 0.], [0., 1.]]),
                     owners=np.array([0, 1, 2]))
        encoder = Mock()
        encoder.encode.return_value = np.array([[1., 0.]])
        with patch.object(agent, "embedding_model", return_value=encoder):
            _, log = agent.retrieve(index, ["82"], candidate_count=1)
        self.assertEqual(log["rankings"][1]["candidates"][0]["bid"], "b2")
        self.assertEqual(len(log["fused"]), 2)
        self.assertAlmostEqual(log["fused"][0]["score"], 1 / 61)

    def test_full_table_and_context_budget(self):
        paragraph = {**self.blocks[0], "text": "See Table 2 for results."}
        selected, _ = agent.select_evidence(
            [paragraph], self.blocks, [], top_blocks=1,
            max_evidence_bytes=1000,
        )
        self.assertEqual(selected, [paragraph, self.blocks[2]])
        kept, log = agent.select_evidence(
            [self.blocks[2]], self.blocks, [paragraph], top_blocks=1,
            max_evidence_bytes=len(json.dumps(paragraph).encode()),
        )
        self.assertEqual(kept, [paragraph])
        self.assertIn("b3", log["omitted_for_budget"])

    def test_cli_writes_teacher_schema_and_protects_raw_file(self):
        inputs = self.root / "inputs.jsonl"
        outputs = self.root / "outputs.jsonl"
        inputs.write_text(json.dumps({
            "instance_id": "test", "paper_id": "synthetic",
            "article_path": str(self.path),
            "claim": {"text": "82%", "claim_type": "comparison",
                      "source_location": "Table 2"},
        }) + "\n")
        args = ["run.py", "--method", "agent", "--input", str(inputs),
                "--output", str(outputs)]
        with patch("sys.argv", args), patch.object(
            agent, "run_agent", return_value={**PREDICTION, "spent": (0, 0)}
        ) as method:
            run.main()
            row = json.loads(outputs.read_text())
            self.assertNotIn("spent", row)
            self.assertEqual(row["instance_id"], "test")
            self.assertEqual(method.call_args.kwargs["model"], agent.MODEL)
            self.assertEqual(method.call_args.kwargs["claim_metadata"],
                             json.loads(inputs.read_text())["claim"])
            with self.assertRaises(SystemExit):
                run.main()
            self.assertEqual(method.call_count, 1)

    def test_cli_resume_skips_completed_claims(self):
        inputs = self.root / "inputs.jsonl"
        outputs = self.root / "resume.jsonl"
        rows = [
            {"instance_id": instance_id, "paper_id": "synthetic",
             "article_path": str(self.path),
             "claim": {"text": instance_id}}
            for instance_id in ("done", "pending")
        ]
        inputs.write_text("".join(json.dumps(row) + "\n" for row in rows))
        outputs.write_text(json.dumps({
            "instance_id": "done", **PREDICTION,
        }) + "\n")
        args = ["run.py", "--method", "agent", "--input", str(inputs),
                "--output", str(outputs), "--resume"]
        with patch("sys.argv", args), patch.object(
            agent, "run_agent", return_value={**PREDICTION, "spent": (0, 0)}
        ) as method:
            run.main()
        self.assertEqual(method.call_count, 1)
        self.assertEqual(method.call_args.args[1], "pending")
        self.assertEqual(len(outputs.read_text().splitlines()), 2)

    def test_rate_limit_retry_is_bounded(self):
        limited = Mock(status_code=429)
        limited.json.return_value = {"error": {"message": "Rate limited"}}
        limited.raise_for_status.side_effect = baseline.requests.HTTPError()
        self.http.return_value = limited
        with patch.object(baseline.time, "sleep") as sleep:
            with self.assertRaises(baseline.requests.HTTPError):
                agent.run_agent(self.path, "82%", hybrid=False)
        self.assertEqual(self.http.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(len(self.events()[-2]["attempts"]), 3)
        self.assertEqual(self.events()[-1]["event"], "failure")

    def test_fixed_provider_disables_fallback(self):
        with patch.dict("os.environ", {"OPENROUTER_PROVIDER": "Relace"}):
            self.run_agent([ANALYSIS, PREDICTION, review()])
        for call in self.http.call_args_list:
            self.assertEqual(call.kwargs["json"]["provider"], {
                "only": ["Relace"], "allow_fallbacks": False})

    def test_cli_resume_rejects_duplicate_results_before_api(self):
        inputs = self.root / "inputs.jsonl"
        outputs = self.root / "duplicate.jsonl"
        inputs.write_text(json.dumps({
            "instance_id": "test", "paper_id": "synthetic",
            "article_path": str(self.path), "claim": {"text": "82%"},
        }) + "\n")
        row = {"instance_id": "test", **PREDICTION}
        outputs.write_text((json.dumps(row) + "\n") * 2)
        args = ["run.py", "--method", "agent", "--input", str(inputs),
                "--output", str(outputs), "--resume"]
        with patch("sys.argv", args), self.assertRaises(SystemExit):
            run.main()
        self.http.assert_not_called()

    def test_baseline_preserves_full_article_and_default_model(self):
        self.http.return_value = api_response(PREDICTION)
        baseline.run_llm_labeling(self.path, "82%")
        request = self.http.call_args.kwargs["json"]
        self.assertIn(self.path.read_text(), request["messages"][1]["content"])
        self.assertEqual(request["model"], "openai/gpt-4o-mini")
        self.assertEqual(self.http.call_count, 1)


if __name__ == "__main__":
    unittest.main()
