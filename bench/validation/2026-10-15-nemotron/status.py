"""Read-only aggregation of development attempts; never calls a model."""
import json
from datetime import datetime, timezone
from pathlib import Path

from mlca.llm.usage import read

base = Path(__file__).resolve().parent
names = [r['dataset'] for r in json.loads((base / 'inputs.json').read_text())]
rows = []
for name in names:
    attempts = sorted((base / name).glob('attempt-*'))
    if not attempts:
        rows.append({'dataset': name, 'attempt': None, 'status': 'not_started'})
    for attempt in attempts:
        file = attempt / 'run-001/.mlca/log/events.jsonl'
        events = [json.loads(x) for x in file.read_text().splitlines()] if file.exists() else []
        manifest_path = attempt / 'bench.json'
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'runs': []}
        entry = manifest['runs'][0] if manifest['runs'] else {}
        ended = any(e['type'] == 'SessionEnded' for e in events)
        intervention = (attempt / 'intervention.json').exists()
        records = read(attempt / 'run-001') if file.exists() else []
        known = [r['cost_usd'] for r in records if r.get('cost_usd') is not None]
        failures = [e for e in events if e['type'] == 'StepFailed']
        continuation_path = attempt / 'development-continuation.json'
        continuation = json.loads(continuation_path.read_text()) if continuation_path.exists() else None
        status = 'interrupted' if intervention else entry.get('status', 'initializing') if ended else 'running'
        if continuation:
            status = 'continued_' + continuation['status']
        rows.append({
            'dataset': name, 'attempt': attempt.name,
            'status': status,
            'original_bench_status': entry.get('status'),
            'development_continuation': continuation,
            'event': events[-1].get('event_id') if events else None,
            'model_calls': len(records),
            'known_cost_usd': sum(known) if known else None,
            'cost_partial': len(known) != len(records),
            'completed_steps': sum(e['type'] == 'StepCompleted' for e in events),
            'failure_category': failures[-1]['payload'].get('category') if failures else entry.get('category'),
        })
(base / 'status.json').write_text(json.dumps({'updated_utc': datetime.now(timezone.utc).isoformat(), 'runs': rows}, indent=2) + '\n')
lines = ['# Development validation status', '', 'Updated UTC: ' + datetime.now(timezone.utc).isoformat(), '',
         '| Dataset | Attempt | Status | Event | Calls | Completed steps | Failure |',
         '|---|---|---|---|---|---|---|']
for r in rows:
    lines.append('| ' + ' | '.join(str(r.get(k, '—')) for k in ['dataset','attempt','status','event','model_calls','completed_steps','failure_category']) + ' |')
(base / 'STATUS.md').write_text('\n'.join(lines) + '\n')
latest = {row['dataset']: row for row in rows}
print(json.dumps(list(latest.values())))
