# Development validation status

Updated UTC: 2026-10-14T22:36:17.477166+00:00

| Dataset | Attempt | Status | Event | Calls | Completed steps | Failure |
|---|---|---|---|---|---|---|
| heart_disease_cleveland_uci | attempt-01 | failed | validate | 27 | 8 | runtime_error:ValueError |
| heart_disease_cleveland_uci | attempt-02 | failed | test | 31 | 9 | runtime_error:ValueError |
| heart_disease_cleveland_uci | attempt-03 | failed | interpret | 36 | 10 | runtime_error:ValueError |
| heart_disease_cleveland_uci | attempt-04 | failed | validate | 26 | 8 | runtime_error:ValueError |
| breast_cancer_diagnostic_uci | attempt-01 | failed | data | 6 | 1 | runtime_error:TypeError |
| breast_cancer_diagnostic_uci | attempt-02 | failed | validate | 26 | 8 | runtime_error:ValueError |
| breast_cancer_diagnostic_uci | attempt-03 | continued_failed | validate | 30 | 8 | runtime_error:ValueError |
| dry_bean_uci | attempt-01 | failed | validate | 30 | 8 | static_check |
| dry_bean_uci | attempt-02 | continued_failed | test | 37 | 9 | runtime_error:ValueError |
| adult_census_uci | attempt-01 | interrupted | eda | 7 | 2 | None |
| adult_census_uci | attempt-02 | failed | data | 4 | 1 | runtime_error:TypeError |
| adult_census_uci | attempt-03 | continued_failed | model | 28 | 7 | runtime_error:TypeError |
| lung_cancer_survival | attempt-01 | failed | features | 17 | 5 | runtime_error:UnicodeDecodeError |
| lung_cancer_survival | attempt-02 | failed | features | 17 | 5 | runtime_error:KeyError |
| lung_cancer_survival | attempt-03 | failed | features | 17 | 5 | fit_rule |
| lung_cancer_survival | attempt-04 | continued_failed | model | 24 | 6 | runtime_error:KeyError |
| gbsg2_breast_cancer_survival | attempt-01 | failed | features | 19 | 5 | runtime_error:KeyError |
| gbsg2_breast_cancer_survival | attempt-02 | failed | features | 17 | 5 | fit_rule |
| gbsg2_breast_cancer_survival | attempt-03 | failed | features | 18 | 5 | runtime_error:ConvergenceError |
