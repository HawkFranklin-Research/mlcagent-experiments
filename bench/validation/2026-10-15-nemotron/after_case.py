"""Queue one authorized table after another finishes; preserve provider stops."""
import json
import subprocess
import sys
import time
from pathlib import Path

base = Path(__file__).resolve().parent
previous, attempt, name, next_attempt = sys.argv[1:]
prior = base / previous / attempt
print('Queued', name, 'after', previous, flush=True)
while not (prior / 'source-revision.json').exists():
    time.sleep(1)
log = prior / 'run-001/.mlca/log/events.jsonl'
records = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
failed = [r for r in records if r['type'] == 'StepFailed']
if failed and failed[-1]['payload'].get('category') == 'provider_error':
    (base / (name + '.blocked.json')).write_text(json.dumps({'status': 'not_started', 'reason': 'persistent provider refusal in preceding run'}, indent=2) + '\n')
    print('Not started: persistent provider refusal', flush=True)
    raise SystemExit(0)
raise SystemExit(subprocess.call([sys.executable, '-u', str(base / 'run_case.py'), name, next_attempt]))
