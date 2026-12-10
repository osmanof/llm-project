"""Score verdicts and block sets by instance ID. Run from the project root."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from itertools import combinations
from statistics import mean, stdev


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.validation import format_issue, read_records  # noqa: E402


def load(path):
    records, issues = read_records(path)
    if issues:
        raise ValueError("\n".join(format_issue(issue) for issue in issues))
    rows = [row for _, row in records]
    if any(not isinstance(row.get("instance_id"), str) for row in rows):
        raise ValueError(f"Missing instance_id in {path}")
    indexed = {row["instance_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate instance IDs in {path}")
    return indexed


def ratio(a, b):
    return a / b if b else 0.0


def score(pairs):
    counts = Counter()
    hits = predicted = expected = 0
    for gold, answer in pairs:
        counts[gold["verdict"], answer["verdict"]] += 1
        evidence = answer.get("predicted_eids",
                              answer.get("supporting_eids", []))
        a = set(evidence)
        b = set(gold["supporting_eids"])
        hits += len(a & b)
        predicted += len(a)
        expected += len(b)
    classes = {}
    for label in sorted({v for pair in counts for v in pair}):
        tp = counts[label, label]
        n = sum(c for (g, _), c in counts.items() if g == label)
        p = sum(c for (_, a), c in counts.items() if a == label)
        classes[label] = dict(support=n, correct=tp, precision=ratio(tp, p),
                              recall=ratio(tp, n), f1=ratio(2 * tp, n + p))
    correct = sum(row["correct"] for row in classes.values())
    macro_f1 = ratio(sum(row["f1"] for row in classes.values()), len(classes))
    return dict(n=len(pairs), correct=correct,
                accuracy=ratio(correct, len(pairs)),
                macro_f1=macro_f1, evidence_hits=hits,
                evidence_predicted=predicted, evidence_expected=expected,
                evidence_precision=ratio(hits, predicted),
                evidence_recall=ratio(hits, expected),
                evidence_f1=ratio(2 * hits, predicted + expected),
                classes=classes)


def compare(gold, answers, inputs):
    if not gold:
        raise ValueError("Reference is empty")
    if set(gold) != set(answers):
        raise ValueError("Prediction and reference IDs differ")
    pairs = [(g, answers[i]) for i, g in gold.items()]
    return dict(overall=score(pairs), papers={
        paper: score([(g, answers[i]) for i, g in gold.items()
                      if inputs[i]["paper_id"] == paper])
        for paper in sorted({inputs[i]["paper_id"] for i in gold})
    }, errors=[i for i in gold if gold[i]["verdict"] != answers[i]["verdict"]])


def robustness(gold, answers, manifest):
    result = {}
    for kind in sorted({row["transformation"] for row in manifest}):
        pairs = [(r["source_instance_id"], r["variant_instance_id"])
                 for r in manifest if r["transformation"] == kind]
        result[kind] = dict(
            before=score([(gold[i], answers[i]) for i, _ in pairs]),
            after=score([(gold[i], answers[j]) for i, j in pairs]),
            verdict_stability=mean(
                answers[i]["verdict"] == answers[j]["verdict"]
                for i, j in pairs),
            evidence_stability=sum(set(answers[i]["predicted_eids"]) ==
                                   set(answers[j]["predicted_eids"])
                                   for i, j in pairs) / len(pairs))
    return result


def usage(events):
    """Sum API charges once per logical call; distinguish missing usage."""
    calls = [e for e in events if e.get("event") == "llm_call"
             or ("request" in e and "latency_seconds" in e)]
    return dict(calls=len(calls),
                http_attempts=sum(len(e.get("attempts", [])) or 1
                                  for e in calls),
                known_usd=sum(e.get("cost_usd") or 0 for e in calls),
                missing_cost=sum(e.get("cost_usd") is None for e in calls),
                api_seconds=sum(e.get("latency_seconds") or 0 for e in calls),
                providers=dict(Counter((e.get("response") or {})
                                       .get("provider", "unknown")
                                       for e in calls)))


def summarize(values):
    """Report arithmetic mean and sample standard deviation over runs."""
    if not values:
        raise ValueError("No values to summarize")
    first = next(value for value in values if value is not None)
    if isinstance(first, dict):
        keys = sorted({key for value in values if isinstance(value, dict)
                       for key in value})
        return {key: summarize([value.get(key) if isinstance(value, dict)
                                else None for value in values])
                for key in keys}
    if isinstance(first, (int, float)):
        numbers = [0 if value is None else value for value in values]
        return {"mean": mean(numbers),
                "std": stdev(numbers) if len(numbers) > 1 else 0.0}


def repeated_robustness(gold, runs, manifest, inputs=None):
    """Compare transformations within runs and fixed inputs across runs."""
    originals = {row["source_instance_id"] for row in manifest}
    variants = {row["variant_instance_id"] for row in manifest}
    expected = originals | variants
    if len(runs) < 2 or any(set(run) != expected for run in runs):
        raise ValueError("Each repeated run must contain all robustness IDs")
    per_run = [robustness(gold, run, manifest) for run in runs]
    if inputs is not None:
        for metrics, answers in zip(per_run, runs):
            for kind, values in metrics.items():
                pairs = [(r["source_instance_id"], r["variant_instance_id"])
                         for r in manifest if r["transformation"] == kind]
                values["papers"] = {
                    paper: {
                        "before": score([
                            (gold[i], answers[i]) for i, _ in pairs
                            if inputs[i]["paper_id"] == paper]),
                        "after": score([(gold[i], answers[j]) for i, j in pairs
                                        if inputs[i]["paper_id"] == paper]),
                    }
                    for paper in sorted({inputs[i]["paper_id"]
                                         for i, _ in pairs})
                }
    groups = {"original": sorted(originals)}
    groups.update({
        kind: sorted(row["variant_instance_id"] for row in manifest
                     if row["transformation"] == kind)
        for kind in sorted({row["transformation"] for row in manifest})
    })
    groups["all"] = sorted(expected)
    stability = {}
    for group, instance_ids in groups.items():
        pairwise = []
        for left, right in combinations(range(len(runs)), 2):
            pairwise.append({
                "left_run": left + 1, "right_run": right + 1,
                "verdict": mean(
                    runs[left][i]["verdict"] == runs[right][i]["verdict"]
                    for i in instance_ids),
                "evidence": mean(
                    set(runs[left][i]["predicted_eids"]) ==
                    set(runs[right][i]["predicted_eids"])
                    for i in instance_ids),
            })
        stability[group] = {
            "n": len(instance_ids), "pairs": pairwise,
            "pairwise_verdict": summarize([p["verdict"] for p in pairwise]),
            "pairwise_evidence": summarize([p["evidence"] for p in pairwise]),
            "unanimous_verdict": mean(
                len({run[i]["verdict"] for run in runs}) == 1
                for i in instance_ids),
            "unanimous_evidence": mean(
                len({frozenset(run[i]["predicted_eids"]) for run in runs}) == 1
                for i in instance_ids),
        }
    return {
        "runs": per_run, "summary": summarize(per_run),
        "between_runs": stability,
        "predictions": {
            i: [{"verdict": run[i]["verdict"],
                 "predicted_eids": run[i]["predicted_eids"]} for run in runs]
            for i in sorted(expected)
        },
    }


def human_summary(raw, corrected):
    """Count edits and recorded human times, keeping missing data explicit."""
    if set(raw) != set(corrected):
        raise ValueError("Raw and corrected coverage differs")
    changes = {field: 0 for field in ("verdict", "evidence", "rationale")}
    changed_instances = 0
    for instance_id, before in raw.items():
        after = corrected[instance_id]
        edited = {
            "verdict": before["verdict"] != after["verdict"],
            "evidence": set(before["predicted_eids"]) !=
            set(after["supporting_eids"]),
            "rationale": before["rationale_short"] != after["rationale"],
        }
        changed_instances += any(edited.values())
        for field in changes:
            changes[field] += edited[field]
    return {
        "n": len(corrected), "changed_instances": changed_instances,
        "changed_fields": changes, **human_times(corrected),
    }


def human_times(records):
    """Summarize recorded time separately from absent human observations."""
    times = [row["human_minutes"] for row in records.values()
             if type(row.get("human_minutes")) in (int, float)
             and row["human_minutes"] >= 0]
    return {
        "time_known_records": len(times),
        "time_missing_records": len(records) - len(times),
        "known_human_minutes": sum(times),
        "mean_known_human_minutes": mean(times) if times else None,
        "review_status": dict(Counter(row.get("review_status", "missing")
                                      for row in records.values())),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold")
    prediction_args = parser.add_mutually_exclusive_group(required=True)
    prediction_args.add_argument("--pred")
    prediction_args.add_argument("--corrections")
    prediction_args.add_argument("--human")
    parser.add_argument("--raw")
    prediction_args.add_argument("--repeats", nargs="+")
    parser.add_argument("--inputs", default="data/submission/inputs.jsonl")
    parser.add_argument("--manifest")
    parser.add_argument("--log", help="Agent JSONL for timing and charges")
    parser.add_argument("--log-offset", type=int, default=0,
                        help="Start of this experiment in the shared log")
    args = parser.parse_args()
    if args.human:
        print(json.dumps(human_times(load(args.human)), indent=2))
        raise SystemExit(0)
    if args.corrections:
        if not args.raw:
            parser.error("--corrections requires --raw")
        metrics = human_summary(load(args.raw), load(args.corrections))
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        raise SystemExit(0)
    if not args.gold:
        parser.error("--gold is required for prediction metrics")
    gold = load(args.gold)
    if args.repeats:
        if not args.manifest:
            parser.error("--repeats requires --manifest")
        rows = [json.loads(line) for line in Path(args.manifest)
                .read_text().splitlines()]
        metrics = repeated_robustness(
            gold, [load(path) for path in args.repeats], rows,
            load(args.inputs))
        usage_rows = []
        for result, filename in zip(metrics["runs"], args.repeats):
            log_path = Path(filename).with_suffix(".log.jsonl")
            if log_path.exists():
                events = (json.loads(line) for line in
                          log_path.read_text().splitlines())
                result["usage"] = usage(events)
                timing_path = Path(filename).with_suffix(".timing.json")
                if timing_path.exists():
                    result["usage"]["wall_seconds"] = json.loads(
                        timing_path.read_text())["wall_seconds"]
                usage_rows.append({
                    key: value for key, value in result["usage"].items()
                    if isinstance(value, (int, float))
                })
        if usage_rows:
            metrics["usage_summary"] = summarize(usage_rows)
            metrics["total_known_usd"] = sum(
                row["known_usd"] for row in usage_rows)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        raise SystemExit(0)
    answers = load(args.pred)
    if args.manifest:
        rows = [json.loads(line) for line in Path(args.manifest)
                .read_text().splitlines()]
        metrics = robustness(gold, answers, rows)
    else:
        metrics = compare(gold, answers, load(args.inputs))
    if args.log:
        with open(args.log, "rb") as stream:
            stream.seek(args.log_offset)
            metrics["usage"] = usage(json.loads(line) for line in stream)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
