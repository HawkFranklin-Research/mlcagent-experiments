import mlca_runtime
import pandas as pd
import json
import os

# Set seed for reproducibility
mlca_runtime.set_seed(0)

# Retrieve declared inputs
inputs = mlca_runtime.inputs()
csv_path = inputs["heart_disease_cleveland_uci"]
protocol_path = inputs["_protocol"]

# Load data and protocol (protocol not needed for summary but read to honor contract)
df = pd.read_csv(csv_path)
with open(protocol_path, "r") as f:
    _ = json.load(f)  # protocol content is not used further

# Build column-wise summary: name, dtype, n_unique, n_missing, pct_missing
summary = []
for col in df.columns:
    col_series = df[col]
    dtype = str(col_series.dtype)
    n_unique = col_series.nunique(dropna=True)
    n_missing = int(col_series.isna().sum())
    pct_missing = round((n_missing / len(df)) * 100, 4) if len(df) > 0 else 0.0
    summary.append({
        "name": col,
        "dtype": dtype,
        "n_unique": n_unique,
        "n_missing": n_missing,
        "pct_missing": pct_missing
    })
summary_df = pd.DataFrame(summary, columns=["name", "dtype", "n_unique", "n_missing", "pct_missing"])

# Save the summary table as schema.json
output_dir = mlca_runtime.output_dir()
output_path = os.path.join(output_dir, "schema.json")
save_table(summary_df, "schema.json")

# Compute and record required facts
n_rows = df.shape[0]
n_columns = df.shape[1]
missing_total = int(df.isna().sum().sum())

record_fact_candidate("n_rows", n_rows, source="schema.json")
record_fact_candidate("n_columns", n_columns, source="schema.json")
record_fact_candidate("missing.total", missing_total, source="schema.json")

# Minimal diagnostic output (≤5 lines)
print(f"Rows: {n_rows}, Columns: {n_columns}, Total missing: {missing_total}")
