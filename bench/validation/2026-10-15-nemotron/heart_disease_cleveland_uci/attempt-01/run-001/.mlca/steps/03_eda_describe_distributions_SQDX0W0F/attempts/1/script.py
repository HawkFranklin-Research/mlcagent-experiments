import mlca_runtime
import pandas as pd
import numpy as np
import json

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()
df_path = inputs["heart_disease_cleveland_uci"]
protocol_path = inputs["_protocol"]

# Load data
df = pd.read_csv(df_path)

# Load protocol JSON
with open(protocol_path, "r") as f:
    protocol = json.load(f)

# Extract target column and excluded columns from protocol
target_col = protocol.get("target") or protocol.get("columns", {}).get("target") or protocol.get("outcome")
if target_col is None:
    # Fallback to the brief's target if not found in protocol
    target_col = "heart_disease_binary"
excluded_cols = protocol.get("excluded_columns", [])

# Determine columns to analyse (exclude any declared exclusions)
analysis_cols = [c for c in df.columns if c not in excluded_cols]

# Identify numeric and categorical columns
numeric_cols = df[analysis_cols].select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df[analysis_cols].select_dtypes(include=['object', 'category', 'bool']).columns.tolist()

n_numeric = len(numeric_cols)
n_categorical = len(categorical_cols)

# Prepare summary rows
summary_rows = []

def add_overall(col):
    """Add overall statistics for a column."""
    if col in numeric_cols:
        series = df[col]
        row = {
            "variable": col,
            "group": "overall",
            "mean": series.mean(),
            "sd": series.std(ddof=0),
            "min": series.min(),
            "median": series.median(),
            "max": series.max(),
            "n_missing": series.isna().sum(),
            "n_levels": np.nan,
            "top_level_share": np.nan
        }
    else:  # categorical
        series = df[col].dropna()
        if series.empty:
            n_levels = 0
            top_share = 0.0
        else:
            freq = series.value_counts(normalize=True)
            n_levels = len(freq)
            top_share = freq.iloc[0] if len(freq) > 0 else 0.0
        row = {
            "variable": col,
            "group": "overall",
            "mean": np.nan,
            "sd": np.nan,
            "min": np.nan,
            "median": np.nan,
            "max": np.nan,
            "n_missing": df[col].isna().sum(),
            "n_levels": n_levels,
            "top_level_share": top_share
        }
    summary_rows.append(row)

def add_group(col, group_val, subdf):
    """Add statistics for a column within a specific target group."""
    if col in numeric_cols:
        series = subdf[col]
        row = {
            "variable": col,
            "group": str(group_val),
            "mean": series.mean(),
            "sd": series.std(ddof=0),
            "min": series.min(),
            "median": series.median(),
            "max": series.max(),
            "n_missing": series.isna().sum(),
            "n_levels": np.nan,
            "top_level_share": np.nan
        }
    else:  # categorical
        series = subdf[col].dropna()
        if series.empty:
            n_levels = 0
            top_share = 0.0
        else:
            freq = series.value_counts(normalize=True)
            n_levels = len(freq)
            top_share = freq.iloc[0] if len(freq) > 0 else 0.0
        row = {
            "variable": col,
            "group": str(group_val),
            "mean": np.nan,
            "sd": np.nan,
            "min": np.nan,
            "median": np.nan,
            "max": np.nan,
            "n_missing": subdf[col].isna().sum(),
            "n_levels": n_levels,
            "top_level_share": top_share
        }
    summary_rows.append(row)

# Compute overall statistics
for col in analysis_cols:
    add_overall(col)

# Compute per-target-class statistics if target is categorical and present in analysis columns
if target_col in analysis_cols and target_col in categorical_cols:
    # Get unique target values (drop NaN)
    target_vals = df[target_col].dropna().unique()
    for val in target_vals:
        subdf = df[df[target_col] == val]
        for col in analysis_cols:
            add_group(col, val, subdf)

# Build summary DataFrame
summary_df = pd.DataFrame(summary_rows, columns=[
    "variable", "group", "mean", "sd", "min", "median", "max",
    "n_missing", "n_levels", "top_level_share"
])

# Round numeric columns to 4 significant digits (using 4 decimal places as proxy)
numeric_summary_cols = ["mean", "sd", "min", "median", "max", "n_missing", "n_levels", "top_level_share"]
summary_df[numeric_summary_cols] = summary_df[numeric_summary_cols].round(4)

# Save the summary table
output_dir = mlca_runtime.output_dir()
save_path = mlca_runtime.save_table(summary_df, "distributions.csv")
# Record facts
mlca_runtime.record_fact_candidate(key="n_numeric", value=n_numeric, source="distributions.csv")
mlca_runtime.record_fact_candidate(key="n_categorical", value=n_categorical, source="distributions.csv")

# Brief console output (max 5 lines)
print(f"Dataset shape: {df.shape}")
print(f"Numeric columns: {n_numeric}")
print(f"Categorical columns: {n_categorical}")
print(f"Summary saved to: {save_path.name}")
