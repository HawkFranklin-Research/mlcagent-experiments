import mlca_runtime
import pandas as pd
import numpy as np
import json

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()
data_path = inputs["heart_disease_cleveland_uci"]
protocol_path = inputs["_protocol"]

# Load data and protocol
df = pd.read_csv(data_path)
with open(protocol_path, "r") as f:
    protocol = json.load(f)

# Determine target column from brief (provided in the problem statement)
target = "heart_disease_binary"
# Exclusions from protocol (if any)
excluded = protocol.get("excluded_columns", [])
# Feature columns: all except target and excluded
feature_cols = [c for c in df.columns if c not in excluded and c != target]

# Separate numeric and categorical features
numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df[feature_cols].select_dtypes(exclude=[np.number]).columns.tolist()

n_numeric = len(numeric_cols)
n_categorical = len(categorical_cols)

# Prepare summary rows
rows = []
for cls in sorted(df[target].dropna().unique()):
    sub = df[df[target] == cls]
    # Numeric columns statistics
    for col in numeric_cols:
        vals = sub[col]
        mean = vals.mean()
        std = vals.std(ddof=0)
        mn = vals.min()
        median = vals.median()
        mx = vals.max()
        n_missing = vals.isna().sum()
        rows.append({
            "target_class": cls,
            "variable": col,
            "type": "numeric",
            "mean": mean,
            "sd": std,
            "min": mn,
            "median": median,
            "max": mx,
            "n_missing": n_missing,
            "n_levels": np.nan,
            "top_level": np.nan,
            "top_level_share": np.nan
        })
    # Categorical columns statistics
    for col in categorical_cols:
        vals = sub[col].dropna()
        n_levels = vals.nunique()
        if not vals.empty:
            top_level = vals.value_counts().index[0]
            top_level_share = vals.value_counts(normalize=True).iloc[0]
        else:
            top_level = None
            top_level_share = 0.0
        rows.append({
            "target_class": cls,
            "variable": col,
            "type": "categorical",
            "mean": np.nan,
            "sd": np.nan,
            "min": np.nan,
            "median": np.nan,
            "max": np.nan,
            "n_missing": np.nan,
            "n_levels": n_levels,
            "top_level": top_level,
            "top_level_share": top_level_share
        })

summary = pd.DataFrame(rows)

# Round numeric columns to 4 significant digits (approx via 4 decimal places)
float_cols = ["mean", "sd", "min", "median", "max", "n_missing", "n_levels", "top_level_share"]
for col in float_cols:
    if col in summary.columns:
        summary[col] = summary[col].round(4)

# Save the summary table
mlca_runtime.save_table(summary, "distributions.csv")

# Record facts about numbers of numeric and categorical columns
mlca_runtime.record_fact_candidate(key="n_numeric", value=n_numeric, source="distributions.csv")
mlca_runtime.record_fact_candidate(key="n_categorical", value=n_categorical, source="distributions.csv")

# Brief diagnostic output (max 5 lines)
print(f"Dataset shape: {df.shape}")
print(f"Numeric columns: {n_numeric}")
print(f"Categorical columns: {n_categorical}")
print(f"Target distribution: {df[target].value_counts().to_dict()}")
