"""Run baseline or agent labeling on the teacher's JSONL inputs."""

import argparse
import json
from pathlib import Path

from jsonschema import validate

from src import baseline
from src.validation import format_issue, read_records, validate_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("baseline", "agent"),
                        required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1017")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--retrieval", choices=("hybrid", "bm25"),
                        default="hybrid")
    parser.add_argument("--no-analysis", action="store_true")
    parser.add_argument("--no-self-check", action="store_true")
    parser.add_argument("--max-search-rounds", type=int, choices=range(3),
                        default=2)
    parser.add_argument("--top-blocks", type=int, default=20)
    parser.add_argument("--max-evidence-bytes", type=int, default=60000)
    parser.add_argument("--resume", action="store_true",
                        help="Keep valid existing predictions and skip them.")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files.")
    schema_dir = baseline.PROJECT_ROOT / "schemas"
    output_schema = json.loads(
        (schema_dir / "prediction.schema.json").read_text(encoding="utf-8")
    )
    issues = validate_file("input", args.input, root=baseline.PROJECT_ROOT)
    if issues:
        parser.error("\n".join(format_issue(issue) for issue in issues))
    rows = [row for _, row in read_records(args.input)[0]]
    completed = {}
    if args.resume and args.output.exists():
        if args.output.stat().st_size:
            issues = validate_file("prediction", args.output,
                                   inputs=args.input,
                                   root=baseline.PROJECT_ROOT)
            if issues:
                parser.error("\n".join(format_issue(issue)
                             for issue in issues))
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            prediction = json.loads(line)
            completed[prediction["instance_id"]] = prediction
    elif args.output.exists() and args.output.stat().st_size:
        parser.error("Output is not empty. Use --resume to continue it.")
    method = baseline.run_llm_labeling
    options = {"model": args.model, "max_tokens": args.max_tokens}
    if args.method == "agent":
        from src.agent import run_agent

        method = run_agent
        options.update(
            hybrid=args.retrieval == "hybrid",
            analyze_claim=not args.no_analysis,
            self_check=not args.no_self_check,
            max_search_rounds=args.max_search_rounds,
            top_blocks=args.top_blocks,
            max_evidence_bytes=args.max_evidence_bytes,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume and args.output.exists() else "w"
    with args.output.open(mode, encoding="utf-8") as output:
        for number, row in enumerate(rows, 1):
            if row["instance_id"] in completed:
                print(f"{number}/{len(rows)} {row['instance_id']}: "
                      "already complete", flush=True)
                continue
            if args.method == "agent":
                options["claim_metadata"] = row["claim"]
            result = method(
                row["article_path"], row["claim"]["text"], **options
            )
            result.pop("spent")
            prediction = {"instance_id": row["instance_id"], **result}
            validate(prediction, output_schema)
            output.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            output.flush()
            print(f"{number}/{len(rows)} {row['instance_id']}: "
                  f"{prediction['verdict']}", flush=True)


if __name__ == "__main__":
    main()
