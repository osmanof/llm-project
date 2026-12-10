"""Score the control experiment only after a human-verified reference exists."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.score import compare, load, usage
from src.validation import format_issue, validate_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gold', type=Path, required=True)
    parser.add_argument('--reviews', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    control = root / 'data/control'
    inputs_path = control / 'inputs.jsonl'
    issues = validate_file('input', inputs_path, root=root)
    issues += validate_file('annotation', args.gold, inputs=inputs_path,
                            root=root)
    issues += validate_file('review', args.reviews, inputs=inputs_path,
                            root=root)
    for method in ['baseline', 'agent']:
        issues += validate_file('prediction', control / f'{method}_raw.jsonl',
                                inputs=inputs_path, root=root)
    if issues:
        parser.error('\n'.join(format_issue(issue) for issue in issues))
    inputs, gold, reviews = load(inputs_path), load(args.gold), load(args.reviews)
    if set(gold) != set(inputs) or set(reviews) != set(inputs):
        parser.error('Reference and independent reviews must cover all six IDs')
    for instance_id, row in gold.items():
        review = reviews[instance_id]
        if (row['method'] != 'final' or
                row['review_status'] not in ['agreed', 'resolved'] or
                row['annotator_id'] == row['reviewer_id'] or
                review['author_id'] != row['annotator_id'] or
                review['reviewer_id'] != row['reviewer_id'] or
                review['source_checked'] is not True or
                (not review['agreed'] and row['review_status'] != 'resolved')):
            parser.error(f'{instance_id}: independent agreement not recorded')
    result = {
        method: compare(gold, load(control / f'{method}_raw.jsonl'), inputs)
        for method in ['baseline', 'agent']
    }
    events = []
    for path in (control / 'logs').glob('*'):
        if path.suffix in ['.json', '.jsonl']:
            events += [json.loads(line) for line in path.read_text().splitlines()]
    result['usage'] = usage(events)
    result['gold_sha256'] = hashlib.sha256(args.gold.read_bytes()).hexdigest()
    result['reviews_sha256'] = hashlib.sha256(args.reviews.read_bytes()).hexdigest()
    result['definitions'] = {
        'macro_f1': 'Union of true and predicted labels; zero division gives 0.',
        'evidence': 'Micro P/R/F1 over (instance_id, bid) pairs.',
        'sample': 'Six human-reviewed claims from one new article.',
    }
    (control / 'metrics.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
