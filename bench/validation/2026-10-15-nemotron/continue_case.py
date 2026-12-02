"""One logged development retry from a failed step; never a new independent run."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from mlca.api import Session
from mlca.evaluation.bench import TaskCard, drive_guided
from mlca.evaluation.metrics import generate
from mlca.llm.usage import read

base = Path(__file__).resolve().parent
name, attempt = sys.argv[1:]
out = base / name / attempt
evidence = out / 'development-continuation.json'
if evidence.exists():
    raise SystemExit('This attempt has already had its one development continuation')
manifest = json.loads((out / 'bench.json').read_text())
assert manifest['measurement_arm'] == 'worker' and manifest['runs'][0]['status'] == 'failed'
card = TaskCard.model_validate(yaml.safe_load((out / 'task_card.local.yaml').read_text()))
revision = json.loads((base / 'source-revision-v4.json').read_text())
session = Session.open(out / 'run-001', client='development-validation',
                       principal=manifest['policy_principal'], policy=True, mode='driver')
result = {'kind': 'development_continuation_not_independent_run',
          'original_bench_status': 'failed', 'source_revision': revision,
          'started_utc': datetime.now(timezone.utc).isoformat(),
          'status': 'running', 'developer': 'agent:codex/implementer'}
try:
    recovery = [q for q in session.questions() if q.get('key') == 'recovery']
    if len(recovery) != 1:
        raise RuntimeError('Expected one supported recovery question; no forced continuation')
    q = recovery[0]
    retry = next(i for i, option in enumerate(q['options'])
                 if option.get('effect', {}).get('kind') == 'retry')
    result['resume_event'] = session.state.current_event
    result['calls_before'] = len(read(session.root))
    evidence.write_text(json.dumps(result, indent=2)+'\n')
    with session.mutation():
        session.emit('Note', {'text': 'Developer-requested single retry after generic engine/prompt fixes; not an independent measured run. Existing failed steps retained.',
                             'source_patch_sha256': revision['patch_sha256'],
                             'approval_policy': manifest['policy_principal']},
                     actor='agent:codex/implementer')
    session.answer_question(q['question_id'], retry)
    session.task_card_sha256 = manifest['task_card_sha256']
    print('Continuing '+name+' from '+session.state.current_event, flush=True)
    drive_guided(session, card)
    result['status'] = 'completed'
except Exception as exc:
    result.update(status='failed', error_type=type(exc).__name__,
                  category=getattr(exc, 'category', 'runtime_error:'+type(exc).__name__),
                  message=session.redact(str(exc)))
finally:
    session.close()
    generate(session)
    session.store.verify()
    result.update(ended_utc=datetime.now(timezone.utc).isoformat(),
                  calls_after=len(read(session.root)),
                  event=session.state.current_event,
                  completed_steps=sum(s['status']=='completed' for s in session.state.steps))
    evidence.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)
