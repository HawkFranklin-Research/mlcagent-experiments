import mlca_runtime
import pandas as pd
import json

# Obtain input paths
inputs = mlca_runtime.inputs()
data_path = inputs["heart_disease_cleveland_uci"]
protocol_path = inputs["_protocol"]

# Load data
df = pd.read_csv(data_path)

# Load protocol (to respect instruction of reading its contents)
protocol_json = json.loads(protocol_path.read_text())
# Extract relevant fields (not used further but read as required)
_task = protocol_json.get("task")
_primary_metric = protocol_json.get("primary_metric")
_outcome_cols = protocol_json.get("outcome_columns", [])
_exclusions = protocol_json.get("exclusions", [])

# Build column summary
summary_rows = []
for col in df.columns:
    dtype = str(df[col].dtype)
    n_unique = df[col].nunique()
    n_missing = df[col].isna().sum()
    pct_missing = (n_missing / len(df)) * 100 if len(df) > 0 else 0.0
    summary_rows.append({
        "name": col,
        "dtype": dtype,
        "n_unique": n_unique,
        "n_missing": int(n_missing),
        "pct_missing": round(pct_missing, 4)
    })
summary_df = pd.DataFrame(summary_rows, columns=["name", "dtype", "n_unique", "n_missing", "pct_missing"])

# Save schema.json as a table
mlca_runtime.save_table(summary_df, "schema.json")

# Compute facts to record
n_rows = len(df)
n_columns = len(df.columns)
missing_total = df.isna().sum().sum()

# Record facts with source schema.json
mlca_runtime.record_fact_candidate(key="n_rows", value=n_rows, source="schema.json")
mlca_runtime.record_fact_candidate(key="n_columns", value=n_columns, source="schema.json")
mlca_runtime.record_fact_candidate(key="missing.total", value=int(missing_total), source="schema.json")

# Optional brief console output (max 5 short lines)
print(f"Rows: {n_rows}, Columns: {n_columns}")
print(f"Total missing values: {missing_total}")
