# Nemotron driver smoke retry — 14 October 2026

One author-authorized retry, using the unchanged smoke_heart_nemotron.yaml card,
the same heart-disease table and pinned model, in a fresh run directory.
Code remains at 8ab39175f4526aecbc57a83b0f5364710d6de49f. Previous attempt preserved.

**Outcome: failed at data / audit_schema after three Worker attempts.**
All 6 model calls succeeded (3 Navigator, 3 Worker), with 5030
input tokens, 7514 output tokens and **$0.00 actual cost**.
The $0.06 budget reservation is not provider billing. No validation/test metrics exist.

Failures from the retained execution records:

- Attempt 1 (sandbox A): NameError: name 'save_table' is not defined
- Attempt 2 (sandbox A): AttributeError: module 'mlca_runtime' has no attribute 'record_fact'
- Attempt 3 (sandbox A): AttributeError: module 'mlca_runtime' has no attribute 'record_fact'

The generated scripts again used runtime helpers incorrectly. The Worker prompt lists
helper names without full signatures; this remains a concrete follow-up, not a fix
made during this retry. No hand-written script or reference fallback was substituted.

Evidence:
- Full run: runs/heart_disease_cleveland_uci/nvidia__nemotron-3-super-120b-a12b_free/smoke-20261014-driver-02/
- Curated export: runs/_smoke/smoke-heart-nemotron-20261014-driver-02/

Log integrity verification and exported-credential scan passed. Scripts, model
requests/responses, all failures, usage and metrics are retained. No further run,
source change, commit, push, upload or publication was performed.
