"""Offline checks for schemas, references and submission coverage."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.validation import PROJECT_ROOT, read_records, validate_file


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.paper = {"paper_id": "p", "title": "Synthetic", "blocks": [
            {"bid": "b1", "kind": "text", "text": "A result."}]}
        self.article = self.root / "paper.json"
        self.article.write_text(json.dumps(self.paper))
        self.input = {
            "instance_id": "c", "paper_id": "p",
            "article_path": "paper.json", "claim": {"text": "Result"}}
        self.inputs = self.write("inputs.jsonl", [self.input])
        self.prediction = {
            "instance_id": "c",
            "verdict": "insufficient",
            "confidence": 0.8, "predicted_eids": [],
            "issue_tags": [], "rationale_short": "Not measured."}

    def write(self, name, rows):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    def check_prediction(self, row):
        return validate_file("prediction", self.write("pred.jsonl", [row]),
                             inputs=self.inputs, root=self.root)

    def test_valid_insufficient_without_evidence(self):
        self.assertEqual(self.check_prediction(self.prediction), [])

    def test_jsonl_errors_have_physical_line(self):
        path = self.root / "bad.jsonl"
        path.write_text('{"instance_id":"ok"}\n{broken\n[]\n\n')
        records, errors = read_records(path)
        self.assertEqual(len(records), 1)
        self.assertEqual([e["line"] for e in errors], [2, 3, 4])

    def test_strict_json(self):
        for value in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}'):
            with self.subTest(value=value):
                path = self.root / "bad.jsonl"
                path.write_text(value)
                self.assertTrue(read_records(path)[1])

    def test_prediction_schema_and_references(self):
        cases = [
            {"verdict": "invalid"}, {"confidence": 2},
            {"confidence": True}, {"issue_tags": ["unknown"]},
            {"predicted_eids": ["missing"]},
            {"predicted_eids": ["b1", "b1"]},
        ]
        for changes in cases:
            with self.subTest(changes=changes):
                errors = self.check_prediction({**self.prediction, **changes})
                self.assertTrue(errors)
                self.assertEqual(errors[-1]["instance_id"], "c")
        row = dict(self.prediction)
        del row["verdict"]
        self.assertTrue(self.check_prediction(row))

    def test_missing_article_mismatched_id_and_leaked_labels(self):
        for changes in [{"article_path": "missing.json"},
                        {"paper_id": "wrong"}, {"verdict": "warranted"},
                        {"claim": {"text": "Result", "evidence": ["b1"]}}]:
            with self.subTest(changes=changes):
                path = self.write("bad-input.jsonl",
                                  [{**self.input, **changes}])
                self.assertTrue(validate_file("input", path, root=self.root))

    def test_duplicate_instance_and_block_ids(self):
        path = self.write("duplicate.jsonl", [self.input, self.input])
        self.assertTrue(validate_file("input", path, root=self.root))
        self.paper["blocks"] *= 2
        self.article.write_text(json.dumps(self.paper))
        self.assertTrue(validate_file("paper", self.article))

    def test_invalid_paper_structure_reports_errors(self):
        for blocks in [None, "bad", [12]]:
            with self.subTest(blocks=blocks):
                self.article.write_text(json.dumps({**self.paper,
                                                    "blocks": blocks}))
                self.assertTrue(validate_file("paper", self.article))

    def test_cli_contract_and_exit_codes(self):
        script = PROJECT_ROOT / "scripts/validate.py"
        command = [sys.executable, str(script), "--kind", "input", "--path",
                   str(self.inputs), "--root", str(self.root)]
        result = subprocess.run(command, cwd=self.root, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.inputs.write_text("not JSON\n")
        result = subprocess.run(command, cwd=self.root, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b":1", result.stdout)


if __name__ == "__main__":
    unittest.main()
