# Nemotron driver smoke — 14 October 2026

**Outcome: failed at data / audit_schema after three Worker attempts.** This is one
live AI-written-code smoke attempt, not a measured repetition or a reference run.

- Code: `8ab39175f4526aecbc57a83b0f5364710d6de49f`; no code changes during this run.
- Table: heart_disease_cleveland_uci, 303 rows and 15 columns; target heart_disease_binary.
- Data SHA-256: `d60c1050744de47db797974b237c3eca6cccb58742b2ccd7c619bb99b581873e`.
- Driver mode, worker arm, Navigator and Worker pinned to `nvidia/nemotron-3-super-120b-a12b:free`.
- One run, split seed 42, $1 budget ceiling, three Worker attempts; extra benchmark cooldown cycles disabled.
- Credential resolved from the existing OS keyring, never copied into the task card.
- Policy confirmations/test unlock are declared in the smoke card; policy actions are not measured human interventions.

## Actual calls and execution

All **6 model calls succeeded**, using the requested model (3 Navigator and 3 Worker).
Provider-reported usage: **4,953 input tokens, 6,232 output tokens, $0.00 actual cost**.
The benchmark's $0.06 reserved-or-actual charge is a conservative budget reservation,
not a provider bill. There was no Navigator fallback. Onboarding completed; three
Worker-generated audit scripts ran at sandbox level **A**, each failing with TypeError.
No validation/test performance result exists.

1. Attempt 1: `mlca_runtime.set_seed()` omitted its required seed argument.
2. Attempt 2: the same seed-argument error remained.
3. Attempt 3: seed argument corrected, but `save_json("schema.json", summary)` reversed
   the arguments. Runtime signature is `save_json(value, name, kind="report")`.

The Worker prompt names these helpers but does not give their full call signatures.
Repairs receive privacy-filtered diagnostics (error type and script line). Explicit
runtime function contracts in the work order are a concrete follow-up to investigate.
No hand-written replacement, code fix or second smoke attempt was made here.

## Evidence

- Task card: `cards/smoke_heart_nemotron.yaml`.
- Original run: `runs/heart_disease_cleveland_uci/nvidia__nemotron-3-super-120b-a12b_free/smoke-20261014-driver-01/`.
- Curated export: `runs/_smoke/smoke-heart-nemotron-20261014-driver-01/` (48 files).
- Event-log integrity verification passed. Exported files passed the actual-credential scan.
- Prompts/responses, all attempted scripts, failures, usage, model catalogue and metrics are retained.

This authorization covered one driver smoke only. No brain-client run, rerun, source
change, commit, push, publication, upload or paper edit was performed.
