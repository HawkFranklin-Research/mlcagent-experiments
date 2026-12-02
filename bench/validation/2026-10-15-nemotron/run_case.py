"""One explicitly selected live development attempt; no alternate implementation."""
import json
import os
import shutil
import sys
from pathlib import Path

from mlca.evaluation.bench import run

base = Path(__file__).resolve().parent
name, attempt = sys.argv[1:]
assert name in {r['dataset'] for r in json.loads((base / 'inputs.json').read_text())}
assert attempt.startswith('attempt-') and attempt[8:].isdigit()
card = base / (name + '.local.yaml')
out = base / name / attempt
revision = Path(os.environ.get('MLCA_VALIDATION_REVISION_FILE', str(base / 'source-revision.json'))).read_bytes()
print('Starting revised driver validation: ' + name + ' ' + attempt, flush=True)
try:
    result = run(card, 1, out, lock_models=True)
    print(json.dumps(result['runs']), flush=True)
finally:
    if out.exists():
        shutil.copyfile(card, out / 'task_card.local.yaml')
        (out / 'source-revision.json').write_bytes(revision)
