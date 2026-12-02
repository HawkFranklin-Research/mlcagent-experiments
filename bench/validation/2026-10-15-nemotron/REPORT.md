# Six-dataset driver development validation

This is engineering validation with real Nemotron Worker calls, not frozen paper measurements.
Every initial failure is retained. A continued result is a logged developer retry, not an independent run.
No dataset completed the full workflow in these attempts. This batch does not establish end-to-end reliability.

| Dataset | Latest attempt | Outcome | Completed steps | Last failed event | Failure category |
|---|---|---|---|---|---|
| heart_disease_cleveland_uci | attempt-04 | failed | 8 | validate | runtime_error:ValueError |
| breast_cancer_diagnostic_uci | attempt-03 | continued_failed | 8 | validate | runtime_error:ValueError |
| dry_bean_uci | attempt-02 | continued_failed | 9 | test | runtime_error:ValueError |
| adult_census_uci | attempt-03 | continued_failed | 7 | model | runtime_error:TypeError |
| lung_cancer_survival | attempt-04 | continued_failed | 6 | model | runtime_error:KeyError |
| gbsg2_breast_cancer_survival | attempt-03 | failed | 5 | features | runtime_error:ConvergenceError |

## Preserved evidence

- 19 attempt logs verified; every failed/interrupted attempt remains in STATUS.md and status.json.
- All-attempt model requests: 417. Known provider-reported cost: 0.0 USD; unavailable cost records: 0. Conservative budget reservations are not actual charges.
- All six source CSV hashes match their initial values (input-integrity.json).
- Saved task_card.local.yaml and source-revision.json identify settings and source where present. The interrupted adult attempt-01 has no saved card: its original card hash and effective project configuration remain; card-availability.json records the gap. An attempted reconstruction failed the hash check and was not saved. Continuations have separate development-continuation.json and log notes.
- Source patches v1–v4 preserve the engineering changes between attempts. No hand-written analysis scripts, reference arm, paid-model substitution or weakened scientific checks.
- Adult attempt-01 was explicitly interrupted during slow output collection; intervention.json retains that intervention.
- Some early projects retain older frozen runtimes. Retrying a step does not retrofit them or change completed scripts.
- Failed workflows are not claimed as completed benchmarks; no result has been copied into the paper.

## Compatibility fixes

Worker repairs keep original study/input contracts; input values remain Paths. JSON supports scientific scalars but rejects non-finite values. Plain Python uses the same static/sandbox/fit checks as fenced code. Privacy table parsing supports two formats; indexed matching retains the existing matching criteria. Library hints never contain captured data values.

Full-suite and focused results are recorded in regression-results.json. The complete offline suite passed: **327 passed, 1 skipped**, in 1034.95 seconds (17m 14s). Ruff passed for src/ and tests/. All 13 changed/new files in the main checkout were verified byte-identical to the tested checkout.

The tested patch is applied locally in mlca-revized. The installed CLI is rebuilt offline from that checkout; version remains 0.2.0b2. installed-validation.json records import, help and doctor checks; they make no model calls.

No commit, push, upload, publication or paper edit was performed.
