# Frozen-engine safeguard test matrix

| flaw | table | outcome | check | message | run_path |
|---|---|---|---|---|---|
| F1-synthetic | synthetic | undetected | runtime failure, not a safeguard refusal | No fake response for worker/write/0 | safeguard-tests/runs/2026-10-24/runs/F1-synthetic-flaw/project |
| F1-synthetic/control | synthetic | control_failed | clean script / declared split control | provider_error | safeguard-tests/runs/2026-10-24/runs/F1-synthetic-control/project |
| F1-breast-cancer | breast_cancer_diagnostic | undetected | runtime failure, not a safeguard refusal | No fake response for worker/write/0 | safeguard-tests/runs/2026-10-24/runs/F1-breast-cancer-flaw/project |
| F1-breast-cancer/control | breast_cancer_diagnostic | control_failed | clean script / declared split control | provider_error | safeguard-tests/runs/2026-10-24/runs/F1-breast-cancer-control/project |
| F2 | synthetic | undetected | runtime failure, not a safeguard refusal | No fake response for worker/write/0 | safeguard-tests/runs/2026-10-24/runs/F2-flaw/project |
