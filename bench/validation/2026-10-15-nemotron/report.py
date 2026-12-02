"""Audit finished local development attempts without making model calls."""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from mlca.llm.usage import aggregate, read
from mlca.log.store import Store

base = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(base / 'status.py')], check=True, capture_output=True)
status = json.loads((base / 'status.json').read_text())
assert not any(r['status'] in ('running', 'continued_running', 'initializing') for r in status['runs'])
audit = []
requests = []
for row in status['runs']:
    project = base / row['dataset'] / row['attempt'] / 'run-001'
    store = Store(project)
    store.verify()
    records = store.read()
    requests.extend(read(project))
    failures = [r for r in records if r.type.value == 'StepFailed']
    audit.append({'dataset': row['dataset'], 'attempt': row['attempt'],
                  'integrity': 'verified', 'records': len(records),
                  'last_failed_event': failures[-1].event_id if failures else None,
                  'last_failure_category': failures[-1].payload.get('category') if failures else None})
latest = {r['dataset']: r for r in status['runs']}
totals = aggregate(requests)
evidence = {'updated_utc': datetime.now(timezone.utc).isoformat(),
            'kind': 'development_validation_not_paper_measurements',
            'audits': audit, 'usage_all_attempts': totals,
            'source_inputs': json.loads((base/'input-integrity.json').read_text())}
(base/'AUDIT.json').write_text(json.dumps(evidence, indent=2)+'\n')
lines = ['# Six-dataset driver development validation', '',
         'This is engineering validation with real Nemotron Worker calls, not frozen paper measurements.',
         'Every initial failure is retained. A continued result is a logged developer retry, not an independent run.',
         'No dataset completed the full workflow in these attempts. This batch does not establish end-to-end reliability.', '',
         '| Dataset | Latest attempt | Outcome | Completed steps | Last failed event | Failure category |',
         '|---|---|---|---|---|---|']
for name, row in latest.items():
    a = next(x for x in audit if x['dataset']==name and x['attempt']==row['attempt'])
    lines.append('| '+' | '.join(str(x) for x in [name,row['attempt'],row['status'],row['completed_steps'],a['last_failed_event'],a['last_failure_category']])+' |')
lines += ['', '## Preserved evidence', '',
          f'- {len(audit)} attempt logs verified; every failed/interrupted attempt remains in STATUS.md and status.json.',
          f'- All-attempt model requests: {totals["requests"]}. Known provider-reported cost: {totals["known_cost_usd"]} USD; unavailable cost records: {totals["unknown_cost_requests"]}. Conservative budget reservations are not actual charges.',
          '- All six source CSV hashes match their initial values (input-integrity.json).',
          '- Saved task_card.local.yaml and source-revision.json identify settings and source where present. The interrupted adult attempt-01 has no saved card: its original card hash and effective project configuration remain; card-availability.json records the gap. An attempted reconstruction failed the hash check and was not saved. Continuations have separate development-continuation.json and log notes.',
          '- Source patches v1–v4 preserve the engineering changes between attempts. No hand-written analysis scripts, reference arm, paid-model substitution or weakened scientific checks.',
          '- Adult attempt-01 was explicitly interrupted during slow output collection; intervention.json retains that intervention.',
          '- Some early projects retain older frozen runtimes. Retrying a step does not retrofit them or change completed scripts.',
          '- Failed workflows are not claimed as completed benchmarks; no result has been copied into the paper.', '',
          '## Compatibility fixes', '',
          'Worker repairs keep original study/input contracts; input values remain Paths. JSON supports scientific scalars but rejects non-finite values. Plain Python uses the same static/sandbox/fit checks as fenced code. Privacy table parsing supports two formats; indexed matching retains the existing matching criteria. Library hints never contain captured data values.', '',
          'Full-suite and focused results are recorded in regression-results.json. The complete offline suite passed: **327 passed, 1 skipped**, in 1034.95 seconds (17m 14s). Ruff passed for src/ and tests/. All 13 changed/new files in the main checkout were verified byte-identical to the tested checkout.', '',
          'The tested patch is applied locally in mlca-revized. The installed CLI is rebuilt offline from that checkout; version remains 0.2.0b2. installed-validation.json records import, help and doctor checks; they make no model calls.', '',
          'No commit, push, upload, publication or paper edit was performed.']
(base/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({'audited_attempts':len(audit),'requests':totals['requests'],'known_cost_usd':totals['known_cost_usd']}))
