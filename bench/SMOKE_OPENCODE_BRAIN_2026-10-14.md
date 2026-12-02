# OpenCode brain-mode smoke — 14 October 2026

**Outcome: failed before an analysis step or MLCA MCP tool invocation.**
One author-authorized brain-mode smoke, not a measured run. No second model attempt.

- Client: OpenCode v2.0.28, private standalone process.
- Model: openrouter/nvidia/nemotron-3-super-120b-a12b:free.
- Table: heart_disease_cleveland_uci, same public table as driver smokes.
- MLCA: detached isolated checkout of 6bfa28f (Worker helper-signature fix).
- Card: cards/smoke_heart_nemotron.brain-opencode.yaml; 600-second client timeout.
- Generated isolated settings deny built-in tools and allow MLCA tools only.
- Credentials passed to OpenCode in process memory, not saved to the card.

## Observed failures

OpenCode emitted a fenced JSON text block describing mlca_open and exited. There
was no actual MCP tool invocation, no submitted script and no completed analysis.
The CLI output has no step_finish usage record: external tokens and cost are
**unavailable**, not zero. MLCA itself made zero model calls, as required in brain mode.

The adapter raised `client_failure`. While recording that failure, the engine
raised `ValueError: Unknown failure category`, because the failure taxonomy does
not accept client_failure. The bench.json finally block retains the failed entry,
and per-project metrics were written, but normal outer benchmark summarization
was interrupted. No failure category or metrics were manually rewritten.

## Connection diagnostics (no additional model call)

- Official Python MCP client initialized the exact configured MLCA server and
  discovered all 16 tools successfully.
- `opencode mcp list` under the generated isolated configuration environment
  returned `No MCP servers configured`.

The observations point to OpenCode configuration/tool exposure as a follow-up;
they do not establish that the MLCA MCP server itself fails. The listing command
and the standalone run can use different client contexts, so the exact adapter
cause still needs confirmation. The failure-taxonomy mismatch is directly confirmed.

## Evidence

- Original: runs/heart_disease_cleveland_uci/nvidia__nemotron-3-super-120b-a12b_free/smoke-20261014-brain-opencode-01/
- Curated: runs/_smoke/smoke-heart-nemotron-20261014-brain-opencode-01/
- brain_output.jsonl, brain_stderr.txt, brain_client.json, prompt, log and metrics retained.
- Log integrity and exported-credential scan passed; private configs, keys, input
  data and environments excluded from the curated export.

No source changes, commits, pushes, uploads, publishing or paper edits. The
isolated checkout remains local; the other coding agent's source tree was not edited.
Claude Code and Codex smoke runs were not launched.
