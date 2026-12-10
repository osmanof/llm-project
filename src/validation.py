"""Strict teacher-schema validation and references to full-paper blocks."""

import json
import math
from pathlib import Path

from jsonschema import Draft202012Validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = {
    "paper": "paper", "input": "claim_input",
    "prediction": "prediction", "annotation": "student_annotation",
    "review": "review",
}


def diagnostic(path, line, instance_id, reason, severity="error"):
    return {"severity": severity, "file": str(path), "line": line,
            "instance_id": instance_id, "reason": reason}


def format_issue(issue):
    location = f"{issue['file']}:{issue['line']}"
    return (f"{issue['severity'].upper()} {location} "
            f"[{issue['instance_id'] or '-'}] {issue['reason']}")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite JSON number {value}")
    return number


def reject_constant(value):
    raise ValueError(f"Non-finite JSON number {value}")


def read_records(path, *, jsonl=True):
    """Return (physical line, object) pairs and all parsing errors."""
    path = Path(path)
    issues = []
    records = []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        return [], [diagnostic(path, 0, None, str(error))]
    if not text.strip():
        return [], [diagnostic(path, 0, None, "File is empty")]
    parts = enumerate(text.splitlines(), 1) if jsonl else [(1, text)]
    for line, value in parts:
        try:
            row = json.loads(value, object_pairs_hook=unique_object,
                             parse_constant=reject_constant,
                             parse_float=finite_float)
            if not isinstance(row, dict):
                raise ValueError("Expected a JSON object")
            records.append((line, row))
        except (ValueError, RecursionError) as error:
            error_line = line
            if not jsonl and isinstance(error, json.JSONDecodeError):
                error_line = error.lineno
            issues.append(diagnostic(path, error_line, None, str(error)))
    return records, issues


def schema_errors(kind, row, path, line):
    schema_path = PROJECT_ROOT / "schemas" / f"{SCHEMAS[kind]}.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    return [diagnostic(
        path, line, row.get("instance_id"),
        f"{'.'.join(map(str, error.absolute_path)) or '$'}: {error.message}",
    ) for error in Draft202012Validator(schema).iter_errors(row)]


def load_paper(path):
    """Validate one paper without changing its text or block order."""
    records, issues = read_records(path, jsonl=False)
    if not records:
        return None, issues
    line, article = records[0]
    issues += schema_errors("paper", article, path, line)
    seen = set()
    blocks = article.get("blocks", [])
    for block in blocks if isinstance(blocks, list) else []:
        if not isinstance(block, dict) or not isinstance(
                block.get("bid"), str):
            continue
        bid = block["bid"]
        if bid in seen:
            issues.append(diagnostic(path, line, None,
                                     f"Duplicate block ID {bid}"))
        seen.add(bid)
    return article, issues


def validate_file(kind, path, *, inputs=None, root=PROJECT_ROOT):
    """Validate a file, and resolve evidence through its current inputs."""
    path, root = Path(path), Path(root)
    if kind == "paper":
        return load_paper(path)[1]
    if kind not in SCHEMAS:
        raise ValueError(f"Unknown validation kind {kind}")
    records, issues = read_records(path)
    references = {}
    if kind != "input" and inputs is not None:
        input_records, input_issues = read_records(inputs)
        issues += validate_file("input", inputs, root=root)
        for _, row in input_records:
            if isinstance(row.get("instance_id"), str):
                references[row["instance_id"]] = row
    elif kind != "input":
        issues.append(diagnostic(path, 0, None,
                                 "--inputs is required for evidence checks"))
    seen = set()
    papers = {}
    for line, row in records:
        issues += schema_errors(kind, row, path, line)
        instance_id = row.get("instance_id")
        if not isinstance(instance_id, str):
            continue
        if instance_id in seen:
            issues.append(diagnostic(path, line, instance_id,
                                     "Duplicate instance_id"))
        seen.add(instance_id)
        source = row if kind == "input" else references.get(instance_id)
        if source is None:
            issues.append(diagnostic(path, line, instance_id,
                                     "Unknown instance_id in inputs"))
            continue
        article_path = source.get("article_path")
        if not isinstance(article_path, str):
            continue
        resolved = (root / article_path).resolve()
        if resolved not in papers:
            papers[resolved] = load_paper(resolved)
        article, article_issues = papers[resolved]
        if article_issues:
            issues.append(diagnostic(
                path, line, instance_id,
                "Invalid article: " + "; ".join(
                    format_issue(issue) for issue in article_issues)))
            continue
        if article["paper_id"] != source.get("paper_id"):
            issues.append(diagnostic(path, line, instance_id,
                                     "paper_id differs from article"))
        block_ids = {block["bid"] for block in article["blocks"]}
        for field in ("predicted_eids", "supporting_eids", "suggested_eids"):
            evidence = row.get(field)
            if not isinstance(evidence, list):
                continue
            unknown = [bid for bid in evidence
                       if isinstance(bid, str) and bid not in block_ids]
            if unknown:
                issues.append(diagnostic(path, line, instance_id,
                                         f"{field}: unknown bids {unknown}"))
        if kind == "review" and row.get("author_id") == row.get("reviewer_id"):
            issues.append(diagnostic(path, line, instance_id,
                                     "Independent reviewer equals author"))
    return issues
