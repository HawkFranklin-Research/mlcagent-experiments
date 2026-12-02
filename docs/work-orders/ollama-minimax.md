# Work order: run the frozen agent with MiniMax M3.1 Flash through Ollama Cloud, on this machine

Repository: `mlcagent-experiments` (this repository). Branch: `master` only; no new branches. Commit locally; do not push.

**Goal:** let the batch controller run MLCA with MiniMax M3.1 Flash, through Ollama's cloud API (`https://ollama.com/v1`, OpenAI-compatible), on this machine. Uses:
- the biomedical studies (after the preregistration);
- optionally the development and held-out tables with this second model.

The model runs in Ollama's cloud; nothing runs on the local GPU.

## Hard rules

1. **Do not change `../mlca-revized`.** The agent is frozen at tag `freeze-v1` (commit `a9f4e35`). MLCA already has the provider type needed (`openai_compatible`), so only this repository's controller changes.
2. **The key:** load it only into the shell with `export OLLAMA_API_KEY="$(cat ~/Documents/ollama-mlca-api.txt)"`.
   - Never print, echo, log or commit it, and never write it to a file.
   - Never put it in a command's arguments.
3. **Never touch existing results.** Every output goes to a new folder. The smoke test writes **outside the repository**, under `/tmp/mlca-smoke-ollama/`, and is deleted afterwards. Never run with `--resume` on an existing batch folder, and never write into `bench/dev-loop/`, `bench/comparison/`, `bench/heldout/`, `bench/automl*/` or `bio-bench/runs/`.
4. No retries to improve an outcome. Failed runs are kept and reported.

## Facts the change relies on (checked in the code)

- In `../mlca-revized/src/mlca/llm/client.py` (around lines 184–235), a provider of kind `openai_compatible`:
  - gets `max_tokens`;
  - gets `reasoning_effort` as a top-level field;
  - gets `response_format: {"type": "json_schema", ...}` only when `structured_outputs` is true. When it is false, no `response_format` is sent, but MLCA's prompts already contain the JSON schema and MLCA still validates every answer, with one repair attempt.
- Usage is read from `usage.prompt_tokens`, `usage.completion_tokens` and `usage.completion_tokens_details.reasoning_tokens`. If Ollama omits a field, MLCA records it as unknown; that is acceptable. Cost is not reported by Ollama, so it is computed later from tokens: $0.15 per million input tokens and $0.60 per million output tokens, free until 2026-10-22 23:59 UTC.
- Ollama's documentation lists `response_format` (JSON mode) and `reasoning_effort` as supported on `/v1/chat/completions`. It does not confirm JSON-**schema** mode, so the smoke test checks it.

## Code changes

### 1. `scripts/comparison.py`

At the `PROVIDERS` dictionary (around line 11), add Ollama and a mapping from the controller's provider name to MLCA's provider type:

```python
PROVIDERS = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "ollama": ("https://ollama.com/v1", "OLLAMA_API_KEY"),
}
# Controller provider name -> MLCA ProviderConfig.kind (MLCA has no dedicated Ollama kind).
PROVIDER_KINDS = {"ollama": "openai_compatible"}


def provider_kind(name):
    return PROVIDER_KINDS.get(name, name)
```

### 2. `scripts/run_batch.py`

1. **Import:** in the `from comparison import (...)` block near the top (around line 22), add `provider_kind`.
2. **Provider type in the per-study configuration:** in `main()`, where `cfg["providers"]["development"]` is built (around line 1044, `"kind": provider_name,`), change it to `"kind": provider_kind(provider_name),`. The `base_url` (`state["endpoint"]`) and `api_key_env` (`PROVIDERS[...][1]`) lines already give the right values.
3. **Structured outputs as a recorded setting:**
   - Add the CLI option `parser.add_argument("--structured-outputs", choices=["on", "off"], default="on")` next to `--max-output-tokens`.
   - In the state dictionary (around line 856), replace `"structured_outputs": True,` with `"structured_outputs": plan["structured_outputs"] if plan else args.structured_outputs == "on",`.
   - On `--resume`, refuse a value that differs from the recorded one, as the code already does for other settings.
4. **Frozen agent on the development tables** (a second model, not development):
   - In the non-plan branch where `stage = (...)` is set (around line 770): when `args.role == "development"`, rails are on and `frozen(CODE)` returns a tag, set `stage = "replication"`.
   - Skip `validate_stage` for `replication`. The condition around line 792 becomes `if not plan and args.role == "development" and stage != "replication":`.
   - The "batch-01 must include all twelve" check (around line 784) applies only when `stage == "development"`.
   - The five-day cap already applies to `development` only; keep it so.
5. **Nothing else changes.** The disk gate, pruning, scoring, accounting, evaluation role and AutoML stay as they are.

### 3. Tests: `tests/test_batch_queue.py` and `tests/test_bio_runner.py`

Follow the existing harness in `test_process_queue_and_resume_never_repeat_finished_studies`: monkeypatched `CODE`, `ROOT`, `entries`, `source_identity`, `git_head`, `runtime_identity`, `disk_needed`, and a `Popen` stub that captures each worker spec. Add:
- `provider_kind("ollama") == "openai_compatible"`; `provider_kind("deepseek") == "deepseek"`.
- A batch with `--provider ollama --model minimax-m3.1-flash --structured-outputs off`. The captured spec's `config.providers.development` must equal:
  - `kind`: `openai_compatible`
  - `base_url`: `https://ollama.com/v1`
  - `api_key_env`: `OLLAMA_API_KEY`
  - `structured_outputs`: `False`

  Set `OLLAMA_API_KEY` to a dummy value in the test with `monkeypatch.setenv`.
- With `frozen` monkeypatched to return `["freeze-test"]`: a development-role batch with `--replicates 3` on all tables gets `state["stage"] == "replication"` and does not call `validate_stage`. Without the tag, the old acceptance rule still applies.
- `--resume` with a different `--structured-outputs` is refused.

Run: `PYTHONPATH=.:scripts:../mlca-revized/src ../mlca-revized/.venv/bin/pytest -q tests --ignore=tests/test_material.py --ignore=tests/test_unsupervised_scorer.py`. All must pass. Then run `ruff check` and `ruff format --check` on the changed files.

## Smoke test (local, real API, writes nothing into the repository)

Prerequisites:
- `git -C ../mlca-revized fetch --tags`
- `git -C ../mlca-revized rev-parse HEAD` is `a9f4e35…`, and `git -C ../mlca-revized tag --points-at HEAD` shows `freeze-v1`.
- `bwrap --version` works; the sandbox needs it.
- At least 10 GB free disk.

1. **Key into the shell** (rule 2): `export OLLAMA_API_KEY="$(cat ~/Documents/ollama-mlca-api.txt)"`.
2. **API probe, at most 3 requests.** With the OpenAI Python client from `../mlca-revized/.venv`, at `base_url="https://ollama.com/v1"` and model `minimax-m3.1-flash`, send a short prompt three ways:
   - (a) plain;
   - (b) with `response_format={"type": "json_schema", "json_schema": {"name": "T", "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}}}`;
   - (c) with `reasoning_effort="low"`.

   Report, for each: HTTP status, whether the reply parses as the requested JSON, and which `usage` fields are present (names and counts only). Print no headers and never the key.
3. **One MLCA study**, outside the repository:

   ```bash
   python scripts/run_batch.py --out /tmp/mlca-smoke-ollama/run-01 --batch 900 \
     --tables breast_cancer_diagnostic --replicates 1 \
     --model minimax-m3.1-flash --provider ollama --reasoning-effort low \
     --structured-outputs <on if probe (b) succeeded, else off> \
     --concurrency 1 --threads 2 --max-output-tokens 32768 --rpm 20
   ```

   If probe (c) failed, leave out `--reasoning-effort`. The tag makes this a `replication` stage, so no development gate applies.
4. **Report:**
   - completed or not, the furthest step and the failure category;
   - requests, repairs, setup agreement and leakage result, wall time;
   - which token fields were recorded;
   - any provider errors or rate-limit waits;
   - whether `test_predictions.parquet` was saved.
5. **Clean up:** delete `/tmp/mlca-smoke-ollama/` after reporting. This smoke run is not a result.

## Deliverables

- One local commit on `master`: the controller change and tests. Do not include this work order's outputs or any smoke files.
- A short report:
  - files changed;
  - test output;
  - the probe table (status, JSON parsed, usage fields);
  - the smoke study results;
  - the recommended `--structured-outputs` and `--reasoning-effort` values for real runs.

## Afterwards (not part of this work order)

Real runs use the same flags, with the outputs listed below. The biomedical runs additionally need the preregistration: tasks approved in `bio-bench/manifest.yaml`, briefs written in `bio-bench/briefs/`, and the data fetched with `scripts/fetch_bio_bench.py --token-file <read token>`.
- **Biomedical studies:** `--role evaluation --data-root data_prep/hf-111de16 --out bio-bench/runs/minimax-m3.1-flash/eval-01`.
- **Development tables, second model:** `--out bench/models/minimax-m3.1-flash/dev-01 --replicates 3` (stage `replication`).
- **Held-out tables:** `--role heldout --out bench/models/minimax-m3.1-flash/heldout-01 --replicates 3`.
