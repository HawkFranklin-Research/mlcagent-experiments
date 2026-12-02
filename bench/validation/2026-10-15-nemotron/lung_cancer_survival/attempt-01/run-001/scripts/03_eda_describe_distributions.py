import mlca_runtime
import pandas as pd
import numpy as np
import json

mlca_runtime.set_seed(42)

# Retrieve input paths
paths = mlca_runtime.inputs()
protocol_path = paths["_protocol"]
data_path = paths["lung_cancer_survival"]

# Load protocol JSON
with open(protocol_path, "r") as f:
    protocol = json.load(f)

# Extract exclusions (if any)
exclusions = protocol.get("excluded_columns", [])

# Load primary data
df = pd.read_csv(data_path)

# Remove excluded columns
df = df.drop(columns=exclusions, errors="ignore")

# Identify column types
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

# Helper for rounding to 4 significant figures
def round_sig(x, sig=4):
    if pd.isna(x) or x == 0:
        return np.nan if pd.isna(x) else 0.0
    return round(x, sig - int(np.floor(np.log10(abs(x)))) - 1)

# Build summary rows
summary_rows = []
for col in df.columns:
    missing = df[col].isna().sum()
    if col in numeric_cols:
        mean = df[col].mean()
        sd = df[col].std(ddof=0)
        mn = df[col].min()
        median = df[col].median()
        mx = df[col].max()
        row = {
            "column": col,
            "dtype": "numeric",
            "mean": mean,
            "sd": sd,
            "min": mn,
            "median": median,
            "max": mx,
            "n_missing": missing,
            "n_levels": np.nan,
            "top_level_share": np.nan,
        }
    else:  # categorical
        n_levels = df[col].nunique()
        top_share = (
            df[col].value_counts(normalize=True).iloc[0]
            if not df[col].dropna().empty
            else np.nan
        )
        row = {
            "column": col,
            "dtype": "categorical",
            "mean": np.nan,
            "sd": np.nan,
            "min": np.nan,
            "median": np.nan,
            "max": np.nan,
            "n_missing": missing,
            "n_levels": n_levels,
            "top_level_share": top_share,
        }
    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

# Apply 4‑significant‑digit rounding to numeric columns
num_cols_to_round = ["mean", "sd", "min", "median", "max"]
for c in num_cols_to_round:
    summary[c] = summary[c].apply(lambda v: round_sig(v) if pd.notna(v) else np.nan)

# Save the summary table
mlca_runtime.save_table(summary, "distributions.csv")

# Record facts about column counts
n_numeric = len(numeric_cols)
n_categorical = len(categorical_cols)
mlca_runtime.record_fact_candidate(
    key="n_numeric", value=n_numeric, source="distributions.csv"
)
mlca_runtime.record_fact_candidate(
    key="n_categorical", value=n_categorical, source="distributions.csv"
)

# Brief diagnostic output (max 5 lines)
print(f"Data shape: {df.shape}")
print(f"Numeric columns: {n_numeric}")
print(f"Categorical columns: {n_categorical}")
print(f"Missing values total: {df.isna().sum().sum()}")
print("Summary saved to distributions.csv")
