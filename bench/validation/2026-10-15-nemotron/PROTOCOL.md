# Six-table driver development validation

Author request: complete the benchmark datasets run and problems (15 October 2026).
This batch validates engineering before a freeze; it is not the preregistered measured benchmark.
Base code: 387d277, isolated checkout /home/prime/.cache/mlca-benchmark-validation-20261015.

Six canonical public tables; unchanged source hashes in inputs.json. One fresh initial attempt
per table, Nemotron nvidia/nemotron-3-super-120b-a12b:free for Navigator and Worker, driver mode,
measurement_arm worker. The LLM writes all analysis code; no reference scripts or substitutions.
Existing templates, seed 42, policy recommendations and declared confirmations/unlock apply.
No extra package approvals. Level A required; level B remains disabled.
Each run is capped at $1 reserved budget and normal three Worker attempts, with no additional
ten-minute provider cooldown cycles. No paid model or automatic model fallback.

Preserve all attempts and logs, actual/unknown usage and cost, refusals, generated code and
validation/test results. Engine bugs may be fixed in the isolated checkout; label changed source
and new attempts explicitly. Never tune on test scores or force a completion. No commits, pushes,
publication, paper edits or scientific claims from this development batch.
A persistent account/provider refusal stops further calls until it can be resolved.

## Revision after the first two attempts

Heart attempt-01 stopped at validation (8 completed steps), lung attempt-01 at features
(5 completed steps). Effective settings inherited a 4096-token local role limit; heart
repair output was truncated. Subsequent local cards explicitly set 16384 output tokens.
The isolated Worker now retains its original work order during repairs, specifies readers
for declared file formats and clarifies that saved complete pipelines take original features.
These are general prompt/configuration changes; all prior attempts and prompts remain intact.

## Runtime scalar correction

Breast attempt-01 exhausted repairs on numpy.int64 JSON values. The runtime save_json
and manifest writer now convert NumPy scalar values to Python scalars. NaN/Infinity
and arbitrary objects remain rejected; 18 focused regressions pass. New projects only
use this runtime; the three still-active initial projects retain their original runtime.
Heart attempt-02 uses this revision plus explicit 16k and the repaired Worker context.

## Named input contract

GBSG2 attempt-01 stopped after using a filename as an inputs() dictionary key. New
work orders explicitly distinguish keys from filename metadata. Fresh runtimes return
a dict subclass that reports a missing key as a safe MLCA-prefixed repair error, without
quoting the requested key or data values. Normal dict access/get semantics are retained.
Focused helper, contract and smoke regressions: 19 passed. Lung attempt-02 uses this revision.

## Indexed privacy lookup correction

EXPLAIN QUERY PLAN on the active adult database confirmed the OR lookup searched
only dataset=?, scanning all fingerprints per returned value. Two UNION ALL branches
use the full (dataset, precision, digest) prefix; result multisets and guard semantics
are unchanged. Helper and row/privacy regressions: 37 passed in 42.31 s.
Adult attempt-01 was explicitly interrupted during EDA output collection (7 completed
model calls retained), with intervention.json. No generated analysis code was replaced.
New attempts use the equivalent indexed lookup. Existing running attempts remain intact.

## Compatibility and presentation parser revision

The stable first revision passed 64 focused regression tests, including legacy classifier
flow, survival initialization, column resolution, fit/index guards and row privacy. A second
isolated checkout adds acceptance of complete standalone Python as well as one Python fence.
It still refuses prose/ambiguous blocks and applies identical static/fit/sandbox checks.
It passed 66 checks in 171.42 s. The source patch/hash is source-revision-v2.json.
Lung attempt-04, GBSG2 attempt-03 and breast attempt-03 use that second revision.
Other queued cases remain on their recorded first revision. Each completed run copies its
source metadata, and original requests/responses remain authoritative.

Heart attempt-03 completed test scoring but failed interpretation, so it is not full
completion. One breast repair consumed all 16384 output tokens as reasoning and returned
no code; this is retained as output_truncated, not hidden or treated as an API outage.
