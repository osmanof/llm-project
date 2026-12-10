"""Offline submission and robustness consistency checks."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.check_submission import check_robustness, check_submission


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.paper = {"title": "Synthetic", "blocks": [
            {"bid": "b1", "kind": "text", "text": "A result."}]}
        self.input = {"claim": {"text": "Result"}}
        self.prediction = {"verdict": "insufficient", "confidence": .8,
                           "predicted_eids": [], "issue_tags": [],
                           "rationale_short": "Not measured."}

    def write(self, name, rows):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    def submission(self):
        inputs, annotations, predictions, reviews = [], [], [], []
        sources = []
        for number, author in enumerate(["alice", "bob", "cara"]):
            paper_id = f"p{number}"
            paper = {**self.paper, "paper_id": paper_id}
            (self.root / f"{paper_id}.json").write_text(json.dumps(paper))
            sources.append({"paper_id": paper_id, "title": "Synthetic",
                            "source": "https://example.org/paper",
                            "authors": ["Researcher"], "year": 2025,
                            "version": "v1"})
            reviewer = ["alice", "bob", "cara"][(number + 1) % 3]
            for claim_number in range(6):
                instance_id = f"{paper_id}_{claim_number}"
                inputs.append({**self.input, "instance_id": instance_id,
                               "paper_id": paper_id,
                               "article_path": f"{paper_id}.json",
                               "claim": {"text": "Result",
                                         "source_location": "Page 1"}})
                predictions.append({**self.prediction,
                                    "instance_id": instance_id})
                annotations.append({"instance_id": instance_id,
                                    "method": "manual",
                                    "verdict": "insufficient",
                                    "supporting_eids": [],
                                    "rationale": "Not measured.",
                                    "annotator_id": author,
                                    "reviewer_id": reviewer,
                                    "changes_from_raw": [],
                                    "review_status": "agreed",
                                    "human_minutes": 1})
                reviews.append({"instance_id": instance_id,
                                "author_id": author, "reviewer_id": reviewer,
                                "agreed": True, "source_checked": True,
                                "note": "Checked source"})
        self.write("submission/inputs.jsonl", inputs)
        self.write("submission/paper_sources.jsonl", sources)
        self.write("submission/reviews.jsonl", reviews)
        for name in ["llm_raw", "agent_raw"]:
            self.write(f"submission/{name}.jsonl", predictions)
        for name in ["manual", "llm_corrected", "agent_corrected", "final"]:
            rows = [{**row, "method": name} for row in annotations]
            filename = "final_annotations" if name == "final" else name
            self.write(f"submission/{filename}.jsonl", rows)
        return self.root / "submission"

    def test_complete_submission(self):
        self.assertEqual(
            check_submission(
                self.submission(),
                root=self.root),
            [])

    def test_incomplete_submission_and_human_metadata(self):
        directory = self.submission()
        (directory / "agent_raw.jsonl").write_text("")
        records = [json.loads(line) for line in
                   (directory / "reviews.jsonl").read_text().splitlines()]
        records[0]["reviewer_id"] = records[0]["author_id"]
        self.write("submission/reviews.jsonl", records)
        errors = check_submission(directory, root=self.root)
        reasons = " ".join(e["reason"] for e in errors)
        self.assertIn("Missing IDs", reasons)
        self.assertIn("reviewer equals author", reasons)

    def test_correction_changes_are_required(self):
        directory = self.submission()
        path = directory / "llm_corrected.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        records[0]["verdict"] = "warranted"
        records[0]["human_minutes"] = None
        self.write("submission/llm_corrected.jsonl", records)
        errors = check_submission(directory, root=self.root)
        self.assertTrue(any("human_minutes" in e["reason"] for e in errors))
        records[0]["human_minutes"] = 1
        self.write("submission/llm_corrected.jsonl", records)
        errors = check_submission(directory, root=self.root)
        self.assertTrue(any("Undocumented" in e["reason"] for e in errors))

    def robustness(self, submission):
        originals = [json.loads(line) for line in
                     (submission / "inputs.jsonl").read_text().splitlines()]
        originals = originals[:8]
        variants, manifest = [], []
        for original in originals:
            source_id = original["instance_id"]
            for kind, suffix in [("claim_paraphrase", "rephrase"),
                                 ("article_format", "format")]:
                row = {**original, "instance_id": source_id + "_" + suffix,
                       "claim": dict(original["claim"])}
                if kind == "claim_paraphrase":
                    row["claim"]["text"] = "Paraphrased synthetic result"
                else:
                    paper = json.loads((self.root / original[
                        "article_path"]).read_text())
                    paper["blocks"][0]["text"] = "A  result.\n"
                    row["article_path"] = "formatted/" + \
                        original["article_path"]
                    path = self.root / row["article_path"]
                    path.parent.mkdir(exist_ok=True)
                    path.write_text(json.dumps(paper))
                variants.append(row)
                manifest.append({"source_instance_id": source_id,
                                 "variant_instance_id": row["instance_id"],
                                 "transformation": kind,
                                 "semantic_equivalence_checked": True,
                                 "checked_by": "cara"})
        self.write("robustness/original_inputs.jsonl", originals)
        self.write("robustness/inputs.jsonl", variants)
        self.write("robustness/manifest.jsonl", manifest)
        self.write("robustness/repeated/inputs.jsonl", originals + variants)
        predictions = [{**self.prediction, "instance_id": row["instance_id"]}
                       for row in originals + variants]
        self.write("robustness/predictions.jsonl", predictions)
        for number in range(1, 4):
            self.write(f"robustness/repeated/run{number}.jsonl", predictions)
            logs = [{"event": "start", "settings": {"synthetic": True}}]
            logs += [{"event": "final", "prediction": {
                k: v for k, v in row.items() if k != "instance_id"}}
                for row in predictions]
            self.write(f"robustness/repeated/run{number}.log.jsonl", logs)
        return self.root / "robustness"

    def test_robustness_content_and_coverage(self):
        submission = self.submission()
        directory = self.robustness(submission)
        members = {"alice", "bob", "cara"}
        issues = check_robustness(directory, submission / "inputs.jsonl",
                                  members, root=self.root)
        self.assertFalse([e for e in issues if e["severity"] == "error"])
        paper_path = self.root / "formatted/p0.json"
        paper = json.loads(paper_path.read_text())
        paper["blocks"][0]["text"] = "Changed numerical result 99"
        paper_path.write_text(json.dumps(paper))
        issues = check_robustness(directory, submission / "inputs.jsonl",
                                  members, root=self.root)
        self.assertTrue(any("content changed" in e["reason"] for e in issues))
        self.write("robustness/repeated/run3.jsonl", [])
        issues = check_robustness(directory, submission / "inputs.jsonl",
                                  members, root=self.root)
        self.assertTrue(any("coverage" in e["reason"] for e in issues))


if __name__ == "__main__":
    unittest.main()
