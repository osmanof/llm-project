"""Check submission coverage, independent reviews and robustness artifacts."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.validation import (  # noqa: E402
    PROJECT_ROOT, diagnostic, format_issue, load_paper, read_records,
    schema_errors, validate_file,
)

FILES = {
    "inputs": "input", "manual": "annotation", "llm_raw": "prediction",
    "llm_corrected": "annotation", "agent_raw": "prediction",
    "agent_corrected": "annotation", "reviews": "review",
    "final_annotations": "annotation",
}


def indexed(path):
    records, _ = read_records(path)
    return {row["instance_id"]: (line, row) for line, row in records
            if isinstance(row.get("instance_id"), str)}


def check_submission(data_dir, *, root=PROJECT_ROOT, robustness_dir=None,
                     expected_claims=18, expected_papers=3,
                     expected_members=3):
    data_dir, root = Path(data_dir), Path(root)
    issues = []
    inputs_path = data_dir / "inputs.jsonl"
    datasets = {}
    for name, kind in FILES.items():
        path = data_dir / f"{name}.jsonl"
        issues += validate_file(kind, path, inputs=inputs_path, root=root)
        datasets[name] = indexed(path)
    inputs = datasets["inputs"]
    expected = set(inputs)
    if len(expected) != expected_claims:
        issues.append(diagnostic(inputs_path, 0, None,
                                 f"Expected {expected_claims} claims, "
                                 f"found {len(expected)}"))
    paper_ids = {row.get("paper_id") for _, row in inputs.values()
                 if isinstance(row.get("paper_id"), str)}
    if len(paper_ids) != expected_papers:
        issues.append(diagnostic(inputs_path, 0, None,
                                 f"Expected {expected_papers} papers"))
    for paper_id in paper_ids:
        count = sum(row.get("paper_id") == paper_id
                    for _, row in inputs.values())
        if count < 6:
            issues.append(diagnostic(inputs_path, 0, None,
                                     f"Paper {paper_id}: less than 6 claims"))
    members = {row.get("annotator_id")
               for _, row in datasets["manual"].values()
               if isinstance(row.get("annotator_id"), str)}
    if len(members) != expected_members:
        issues.append(diagnostic(data_dir / "manual.jsonl", 0, None,
                                 f"Expected {expected_members} annotator IDs"))
    for member in members:
        count = sum(row.get("annotator_id") == member
                    for _, row in datasets["manual"].values())
        if count < 6:
            issues.append(diagnostic(data_dir / "manual.jsonl", 0, None,
                                     f"{member}: less than 6 claims"))
    for name, records in datasets.items():
        path = data_dir / f"{name}.jsonl"
        missing, extra = expected - set(records), set(records) - expected
        if missing or extra:
            issues.append(diagnostic(path, 0, None,
                                     f"Missing IDs {sorted(missing)}; "
                                     f"extra IDs {sorted(extra)}"))
        for instance_id, (line, row) in records.items():
            if schema_errors(FILES[name], row, path, line):
                continue
            if "method" in row:
                method = "final" if name == "final_annotations" else name
                if row["method"] != method:
                    issues.append(diagnostic(path, line, instance_id,
                                             f"Expected method={method}"))
            for field in ("annotator_id", "reviewer_id", "author_id"):
                if row.get(field) is not None and row[field] not in members:
                    issues.append(diagnostic(path, line, instance_id,
                                             f"Unknown participant {field}"))
            if name == "manual" and row.get("changes_from_raw"):
                issues.append(diagnostic(path, line, instance_id,
                                         "Manual changes_from_raw must be []"))
            if name == "final_annotations":
                if row.get("review_status") not in ("agreed", "resolved"):
                    issues.append(diagnostic(path, line, instance_id,
                                             "Final annotation is unresolved"))
                if not row.get("reviewer_id") or row.get(
                        "reviewer_id") == row.get("annotator_id"):
                    issues.append(diagnostic(path, line, instance_id,
                                             "Independent reviewer needed"))
            if name == "inputs":
                claim = row.get("claim")
                if isinstance(claim, dict) and not claim.get(
                        "source_location"):
                    issues.append(diagnostic(path, line, instance_id,
                                             "Missing claim source_location"))
                article_path = row.get("article_path")
                if isinstance(article_path, str) and Path(
                        article_path).is_absolute():
                    issues.append(diagnostic(path, line, instance_id,
                                             "Use relative article_path"))
            if name in ("llm_corrected", "agent_corrected"):
                raw_name = name.replace("corrected", "raw")
                raw_pair = datasets[raw_name].get(instance_id)
                if raw_pair and not schema_errors(
                        "prediction", raw_pair[1],
                        data_dir / f"{raw_name}.jsonl", raw_pair[0]):
                    raw = raw_pair[1]
                    changes = changed_fields(raw, row)
                    notes = row.get("changes_from_raw")
                    if changes and not notes:
                        issues.append(diagnostic(path, line, instance_id,
                                                 "Undocumented changes: "
                                                 f"{changes}"))
                    if not changes and notes:
                        issues.append(diagnostic(path, line, instance_id,
                                                 "Declared edits absent",
                                                 "warning"))
    for instance_id in expected:
        manual = datasets["manual"].get(instance_id)
        review = datasets["reviews"].get(instance_id)
        final = datasets["final_annotations"].get(instance_id)
        if manual and review:
            line, row = review
            if row.get("author_id") != manual[1].get("annotator_id"):
                issues.append(diagnostic(data_dir / "reviews.jsonl", line,
                                         instance_id,
                                         "Review author differs from manual"))
            if row.get("source_checked") is not True:
                issues.append(diagnostic(data_dir / "reviews.jsonl", line,
                                         instance_id, "Source not checked"))
            if final and final[1].get("reviewer_id") != row.get("reviewer_id"):
                issues.append(diagnostic(data_dir / "final_annotations.jsonl",
                                         final[0], instance_id,
                                         "Final reviewer differs from review"))
            if row.get("agreed") is False and final and final[1].get(
                    "review_status") != "resolved":
                issues.append(diagnostic(data_dir / "final_annotations.jsonl",
                                         final[0], instance_id,
                                         "Set resolved after disagreement"))
    issues += check_sources(data_dir / "paper_sources.jsonl", paper_ids)
    if robustness_dir is not None:
        issues += check_robustness(Path(robustness_dir), inputs_path, members,
                                   root=root)
    return issues


def changed_fields(raw, corrected):
    pairs = (("verdict", "verdict"), ("predicted_eids", "supporting_eids"),
             ("rationale_short", "rationale"))
    return [target for source, target in pairs
            if (set(raw.get(source, [])) != set(corrected.get(target, []))
                if source == "predicted_eids"
                else raw.get(source) != corrected.get(target))]


def check_sources(path, expected):
    records, issues = read_records(path)
    seen = set()
    for line, row in records:
        paper_id = row.get("paper_id")
        if not isinstance(paper_id, str):
            issues.append(diagnostic(path, line, None, "Missing paper_id"))
            continue
        if paper_id in seen:
            issues.append(diagnostic(path, line, None,
                                     f"Duplicate paper_id {paper_id}"))
        seen.add(paper_id)
        for field in ("title", "source", "version"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                issues.append(diagnostic(path, line, None,
                                         f"Missing source metadata {field}"))
        if (not isinstance(row.get("authors"), list) or not row["authors"]
                or any(not isinstance(author, str) or not author.strip()
                       for author in row["authors"])):
            issues.append(
                diagnostic(
                    path,
                    line,
                    None,
                    "Missing source authors"))
        if type(row.get("year")) is not int or row["year"] < 1800:
            issues.append(diagnostic(path, line, None, "Invalid source year"))
    if seen != expected:
        issues.append(diagnostic(path, 0, None,
                                 "Source paper IDs do not match inputs"))
    return issues


def check_robustness(directory, source_inputs, members, *, root=PROJECT_ROOT):
    issues = []
    originals = indexed(source_inputs)
    original_path = directory / "original_inputs.jsonl"
    variants_path = directory / "inputs.jsonl"
    issues += validate_file("input", original_path, root=root)
    issues += validate_file("input", variants_path, root=root)
    selected = indexed(original_path)
    variants = indexed(variants_path)
    if len(selected) != 8 or len(variants) != 16:
        issues.append(diagnostic(directory, 0, None,
                                 "Expected 8 originals and 16 variants"))
    for instance_id, (line, row) in selected.items():
        if instance_id not in originals or row != originals[instance_id][1]:
            issues.append(diagnostic(original_path, line, instance_id,
                                     "Original differs from source inputs"))
    manifest_path = directory / "manifest.jsonl"
    records, errors = read_records(manifest_path)
    issues += errors
    seen = set()
    pairs = set()
    for line, row in records:
        source = row.get("source_instance_id")
        variant = row.get("variant_instance_id")
        kind = row.get("transformation")
        if not isinstance(variant, str) or variant in seen:
            issues.append(diagnostic(manifest_path, line, source,
                                     "Missing or duplicate variant ID"))
            continue
        seen.add(variant)
        if (not isinstance(source, str) or source not in selected
                or variant not in variants):
            issues.append(diagnostic(manifest_path, line, source,
                                     "Unknown source or variant ID"))
            continue
        if kind not in ("claim_paraphrase", "article_format") or (
                source, kind) in pairs:
            issues.append(diagnostic(manifest_path, line, source,
                                     "Invalid or repeated transformation"))
            continue
        pairs.add((source, kind))
        if row.get("semantic_equivalence_checked") is not True:
            issues.append(diagnostic(manifest_path, line, source,
                                     "Human equivalence confirmation missing"))
        if not isinstance(row.get("checked_by"),
                          str) or row["checked_by"] not in members:
            issues.append(diagnostic(manifest_path, line, source,
                                     "Unknown equivalence verifier"))
        original = selected[source][1]
        transformed = variants[variant][1]
        if (schema_errors("input", original, original_path, 1) or
                schema_errors("input", transformed, variants_path, 1)):
            continue
        if original.get("paper_id") != transformed.get("paper_id"):
            issues.append(diagnostic(manifest_path, line, source,
                                     "Variant paper_id differs"))
        if kind == "claim_paraphrase":
            if original.get("article_path") != transformed.get("article_path"):
                issues.append(diagnostic(manifest_path, line, source,
                                         "Paraphrase changes article_path"))
            original_claim = original.get("claim", {})
            variant_claim = transformed.get("claim", {})
            if {k: v for k, v in original_claim.items() if k != "text"} != {
                    k: v for k, v in variant_claim.items() if k != "text"}:
                issues.append(diagnostic(manifest_path, line, source,
                                         "Paraphrase changes claim metadata"))
        else:
            if original.get("claim") != transformed.get("claim"):
                issues.append(diagnostic(manifest_path, line, source,
                                         "Formatting changes claim"))
            if original.get("article_path") == transformed.get("article_path"):
                issues.append(diagnostic(manifest_path, line, source,
                                         "Formatting needs separate article"))
            left, left_errors = load_paper(
                Path(root) / original["article_path"])
            right, right_errors = load_paper(
                Path(root) / transformed["article_path"])
            if not left_errors and not right_errors:
                left = normalize_paper(left)
                right = normalize_paper(right)
                if left != right:
                    issues.append(diagnostic(manifest_path, line, source,
                                             "Paper content changed"))
    expected_pairs = {(i, kind) for i in selected for kind in
                      ("claim_paraphrase", "article_format")}
    if pairs != expected_pairs or seen != set(variants):
        issues.append(diagnostic(manifest_path, 0, None,
                                 "Manifest coverage differs from variants"))
    combined = directory / "repeated/inputs.jsonl"
    if combined.exists():
        issues += validate_file("input", combined, root=root)
        actual = {i: row for i, (_, row) in indexed(combined).items()}
        expected = {i: row for i, (_, row) in (selected | variants).items()}
        if actual != expected:
            issues.append(diagnostic(combined, 0, None,
                                     "Repeated input mismatch"))
    expected_ids = set(selected) | set(variants)
    result_paths = [(directory / "predictions.jsonl", expected_ids, combined)]
    result_paths += [(directory / f"repeated/run{n}.jsonl",
                      set(selected) | set(variants), combined)
                     for n in range(1, 4)]
    for path, expected, input_path in result_paths:
        issues += validate_file("prediction", path,
                                inputs=input_path, root=root)
        if set(indexed(path)) != expected:
            issues.append(diagnostic(path, 0, None,
                                     "Robustness result coverage differs"))
    issues += check_run_logs(directory)
    issues.append(diagnostic(manifest_path, 0, None,
                             "Human equivalence is recorded; "
                             "variant authorship is unknown", "warning"))
    return issues


def check_run_logs(directory):
    """Check the recorded repetitions without invoking a model."""
    issues = []
    common_settings = None
    for number in range(1, 4):
        path = directory / f"repeated/run{number}.log.jsonl"
        events, errors = read_records(path)
        issues += errors
        finals = [row for _, row in events if row.get("event") == "final"]
        predictions = [row for _, row in read_records(
            directory / f"repeated/run{number}.jsonl")[0]]
        if [row.get("prediction") for row in finals] != [
                {k: v for k, v in row.items() if k != "instance_id"}
                for row in predictions]:
            issues.append(diagnostic(path, 0, None,
                                     "Final log differs from predictions"))
        for line, event in events:
            if event.get("event") == "start":
                settings = event.get("settings")
                if common_settings is None:
                    common_settings = settings
                if settings != common_settings:
                    issues.append(diagnostic(path, line, None,
                                             "Run settings differ"))
            if event.get("event") == "llm_call":
                request = event.get("request") or {}
                model = "deepseek/deepseek-v4.1-flash-1017"
                if (request.get("model") != model or
                        request.get("provider") != {
                            "only": ["Relace"], "allow_fallbacks": False}):
                    issues.append(diagnostic(path, line, None,
                                             "Model or routing differs"))
                if event.get("status") == "success" and (
                        event.get("provider") != "Relace" or
                        event.get("served_model") != model):
                    issues.append(diagnostic(path, line, None,
                                             "Served model/provider differs"))
                if event.get("cost_usd") is None:
                    issues.append(diagnostic(path, line, None,
                                             "Unknown API charge", "warning"))
            if event.get("event") == "failure":
                issues.append(diagnostic(path, line, None,
                                         "Incomplete attempt", "warning"))
    return issues


def normalize_paper(paper):
    return {**paper, "blocks": [
        {**block, "text": " ".join(block["text"].split())}
        for block in paper["blocks"]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--robustness-dir", type=Path)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    robustness_dir = args.robustness_dir or args.data_dir.parent / "robustness"
    issues = check_submission(args.data_dir, root=args.root,
                              robustness_dir=robustness_dir)
    for issue in issues:
        print(format_issue(issue))
    errors = sum(issue["severity"] == "error" for issue in issues)
    print(f"Submission: {errors} error(s), {len(issues) - errors} warning(s)")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
