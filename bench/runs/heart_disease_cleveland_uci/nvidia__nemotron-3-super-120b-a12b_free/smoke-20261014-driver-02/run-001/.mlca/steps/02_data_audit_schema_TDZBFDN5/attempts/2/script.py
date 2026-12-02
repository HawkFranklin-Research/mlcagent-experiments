import mlca_runtime
import pandas as pd
import json
import os

mlca_runtime.set_seed(0)

inputs = mlca_runtime.inputs()
csv_path = inputs["heart_disease_cleveland_uci"]
protocol_path = inputs["_protocol"]

df = pd.read_csv(csv_path)
with open(protocol_path, "r") as f:
    _ = json.load(f)

summary = []
for col in df.columns:
    s = df[col]
    dtype = str(s.dtype)
    n_unique = s.nunique(dropna=True)
    n_missing = int(s.isna().sum())
    pct_missing = round((n_missing / len(df)) * 100, 4) if len(df) > 0 else 0.0
    summary.append({
        "name": col,
        "dtype": dtype,
        "n_unique": n_unique,
        "n_missing": n_missing,
        "pct_missing": pct_missing
    })
summary_df = pd.DataFrame(summary, columns=["name", "dtype", "n_unique", "n_missing", "pct_missing"])

output_dir = mlca_runtime.output_dir()
output_path = os.path.join(output_dir, "schema.json")
mlca_runtime.save_table(summary_df, "schema.json")

n_rows = df.shape[0]
n_columns = df.shape[1]
missing_total = int(df.isna().sum().sum())

mlca_runtime.record_fact("n_rows", n_rows, source="schema.json")
mlca_runtime.record_fact("n_columns", n_columns, source="schema.json")
mlca_runtime.record_fact("missing.total", missing_total, source="schema.json")

print(f"Rows: {n_rows}, Columns: {n_columns}, Total missing: {missing_total}")
