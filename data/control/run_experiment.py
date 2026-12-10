"""Run frozen baseline/agent with isolated logs and no reference access."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dotenv import load_dotenv
from src import agent, baseline
import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    control = root / 'data/control'
    version = json.loads((control / 'version.json').read_text())
    if args.env_file:
        load_dotenv(args.env_file)
    os.environ['OPENROUTER_PROVIDER'] = version['provider']
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    for name, digest in version['code_sha256'].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Frozen code changed: {name}')
    log_dir = control / 'logs'
    log_dir.mkdir(exist_ok=True)
    original_log = baseline.write_log
    original_call = baseline.call_llm
    charges = []
    for path in log_dir.glob('*'):
        if path.suffix not in ('.json', '.jsonl'):
            continue
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record.get('event') == 'llm_call':
                charges.append(record.get('cost_usd')
                               if record.get('cost_usd') is not None else .05)

    def isolated_log(path, record):
        original_log(log_dir / Path(path).name, record)

    def guarded_call(*call_args, **call_kwargs):
        if sum(charges) + .05 > .50:
            raise RuntimeError('Control spending reserve reached $0.50.')
        answer, record = original_call(*call_args, **call_kwargs)
        charges.append(record['cost_usd'])
        if (record['served_model'] != version['model'] or
                record['provider'] != version['provider']):
            raise RuntimeError('Unexpected served model or provider.')
        return answer, record

    baseline.write_log = isolated_log
    agent.write_log = isolated_log
    baseline.call_llm = guarded_call
    agent.call_llm = guarded_call
    for method in ['baseline', 'agent']:
        started = time.time()
        output_path = control / f'{method}_raw.jsonl'
        progress_path = control / f'{method}_progress.log'
        completed = (len(output_path.read_text().splitlines())
                     if output_path.exists() else 0)
        if completed == 6:
            print(f'{method}: 6/6 already complete', flush=True)
            continue
        sys.argv = ['run.py', '--method', method,
                    '--input', str(control / 'inputs.jsonl'),
                    '--output', str(output_path), '--resume',
                    '--model', version['model'],
                    '--max-tokens', str(version['max_tokens'])]
        # Preserve blind manual annotation by keeping verdicts out of console.
        original_stdout = sys.stdout
        try:
            with progress_path.open('a') as progress:
                sys.stdout = progress
                run.main()
        finally:
            sys.stdout = original_stdout
            with (control / 'execution.jsonl').open('a') as execution:
                execution.write(json.dumps({
                    'method': method, 'started_unix': started,
                    'finished_unix': time.time(),
                    'wall_seconds': time.time() - started,
                    'completed': (len(output_path.read_text().splitlines())
                                  if output_path.exists() else 0),
                }) + '\n')
        print(f'{method}: 6/6 complete', flush=True)
    print(f'Known requests plus reserved unknown cost: ${sum(charges):.8f}',
          flush=True)


if __name__ == '__main__':
    main()
