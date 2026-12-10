"""Validate teacher-format articles, inputs, predictions and human records."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.validation import (  # noqa: E402
    PROJECT_ROOT, format_issue, validate_file,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=(
        "paper", "input", "prediction", "annotation", "review"))
    parser.add_argument("--path", required=True, type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    if args.kind in ("prediction", "annotation", "review") and not args.inputs:
        parser.error("--inputs is required for record-to-paper checks")
    paths = sorted(args.path.glob("*.json")) if args.path.is_dir() else [
        args.path]
    issues = []
    paper_ids = set()
    for path in paths:
        issues += validate_file(args.kind, path, inputs=args.inputs,
                                root=args.root)
        if args.kind == "paper":
            from src.validation import diagnostic, read_records
            records, _ = read_records(path, jsonl=False)
            if records and isinstance(records[0][1].get("paper_id"), str):
                paper_id = records[0][1]["paper_id"]
                if paper_id in paper_ids:
                    issues.append(diagnostic(path, 1, None,
                                             f"Duplicate paper_id {paper_id}"))
                paper_ids.add(paper_id)
    if not paths:
        parser.error("No article files found")
    for issue in issues:
        print(format_issue(issue))
    print(f"Checked {len(paths)} file(s), {len(issues)} error(s)")
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
