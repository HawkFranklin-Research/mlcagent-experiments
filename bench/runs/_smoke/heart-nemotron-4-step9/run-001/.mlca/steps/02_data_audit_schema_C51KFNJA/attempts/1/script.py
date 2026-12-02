import mlca_runtime
import pandas as pd
import json

# Set seed for reproducibility
mlca_runtime.set_seed(0)

# Obtain input paths
inputs = mlca_runtime.inputs()
csv_path = inputs["heart_disease_cleveland_uci"]
protocol_path = inputs["_protocol"]

# Load data and protocol
df = pd.read_csv(csv_path)
with open(protocol_path, 'r') as f:
    protocol = json.load(f)

# Extract protocol information
outcome_cols = protocol.get('outcome columns', [])
excluded_cols = protocol.get('excluded_columns', [])

# Determine feature columns (exclude outcome and any excluded columns)
cols_to_drop = set(outcome_cols + excluded_cols)
df_features = df.drop(columns=cols_to_drop, errors='ignore')

# Build schema table: one row per column
schema_records = []
for col in df_features.columns:
    dtype = str(df_features[col].dtype)
    n_unique = df_features[col].nunique()
    n_missing = int(df_features[col].isna().sum())
    pct_missing = round((n_missing / len(df_features)) * 100.0, 4)
    schema_records.append({
        'name': col,
        'dtype': dtype,
        'n_unique': n_unique,
        'n_missing': n_missing,
        'pct_missing': pct_missing
    })

schema_df = pd.DataFrame(schema_records)

# Save schema table as JSON
mlca_runtime.save_table(schema_df, "schema.json")

# Compute and record facts from the original dataset
n_rows = len(df)
n_columns = len(df.columns)
missing_total = int(df.isna().sum().sum())

mlca_runtime.record_fact_candidate("n_rows", n_rows, unit=None, source="schema.json")
mlca_runtime.record_fact_candidate("n_columns", n_columns, unit=None, source="schema.json")
mlca_runtime.record_fact_candidate("missing.total", missing_total, unit=None, source="schema.json")

# Brief diagnostic output (within allowed limits)
print(f"Data shape: {df.shape}")
print(f"Schema entries: {len(schema_df)}")
print(f"Total missing values: {missing_total}")
