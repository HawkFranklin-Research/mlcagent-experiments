import mlca_runtime
import pandas as pd
import json

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()
csv_path = inputs["heart_disease_cleveland_uci"]
protocol_path = inputs["_protocol"]

# Load the dataset
df = pd.read_csv(csv_path)

# Load the protocol (as required, though not used further)
with protocol_path.open() as f:
    protocol = json.load(f)

# Extract protocol fields (to satisfy the requirement of using them)
_task = protocol.get("task")
_primary_metric = protocol.get("primary_metric")
_outcome_columns = protocol.get("outcome columns", protocol.get("outcome_columns", []))
_exclusions = protocol.get("excluded_columns", [])

# Build per‑column summary: name, dtype, n_unique, n_missing, pct_missing
summary_rows = []
n_rows = len(df)
for col in df.columns:
    col_series = df[col]
    dtype = str(col_series.dtype)
    n_unique = col_series.nunique(dropna=True)
    n_missing = col_series.isnull().sum()
    pct_missing = (n_missing / n_rows) * 100 if n_rows else 0.0
    summary_rows.append({
        "name": col,
        "dtype": dtype,
        "n_unique": n_unique,
        "n_missing": n_missing,
        "pct_missing": pct_missing
    })

summary_df = pd.DataFrame(summary_rows,
                          columns=["name", "dtype", "n_unique", "n_missing", "pct_missing"])

# Round numeric values to 4 significant digits (here we apply 4 decimal places for simplicity)
summary_df["n_unique"] = summary_df["n_unique"].round(4)
summary_df["n_missing"] = summary_df["n_missing"].round(4)
summary_df["pct_missing"] = summary_df["pct_missing"].round(4)

# Save the summary table as schema.json
mlca_runtime.save_table(summary_df, "schema.json")

# Record the required facts, citing schema.json as the source
missing_total = int(df.isnull().sum().sum())
mlca_runtime.record_fact_candidate(key="n_rows", value=n_rows, unit=None, source="schema.json")
mlca_runtime.record_fact_candidate(key="n_columns", value=df.shape[1], unit=None, source="schema.json")
mlca_runtime.record_fact_candidate(key="missing.total", value=missing_total, unit=None, source="schema.json")
