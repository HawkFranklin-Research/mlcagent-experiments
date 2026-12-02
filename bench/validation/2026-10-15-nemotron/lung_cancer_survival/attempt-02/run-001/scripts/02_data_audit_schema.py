import mlca_runtime
import pandas as pd
import json

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()
lung_path = inputs['lung_cancer_survival']
protocol_path = inputs['_protocol']

# Read the data files
df = pd.read_csv(lung_path)
with open(protocol_path, 'r') as f:
    protocol = json.load(f)  # loaded but not further needed for this task

# Build schema table: one row per column
schema_rows = []
for col in df.columns:
    col_series = df[col]
    dtype = str(col_series.dtype)
    n_unique = col_series.nunique(dropna=True)
    n_missing = int(col_series.isna().sum())
    pct_missing = round((n_missing / len(df)) * 100, 4)  # 4 significant digits
    schema_rows.append({
        'name': col,
        'dtype': dtype,
        'n_unique': n_unique,
        'n_missing': n_missing,
        'pct_missing': pct_missing
    })

schema_df = pd.DataFrame(schema_rows)

# Determine output directory and save the schema table
output_dir = mlca_runtime.output_dir()
mlca_runtime.save_table(schema_df, "schema.json", caption="")

# Compute facts to record
n_rows = df.shape[0]
n_columns = df.shape[1]
missing_total = df.isna().sum().sum()

# Record facts with source referencing the saved schema.json
mlca_runtime.record_fact_candidate("n_rows", n_rows, source="schema.json")
mlca_runtime.record_fact_candidate("n_columns", n_columns, source="schema.json")
mlca_runtime.record_fact_candidate("missing.total", missing_total, source="schema.json")

# Brief diagnostic output (within allowed limits)
print(f"Data shape: {df.shape}, Total missing values: {missing_total}")
