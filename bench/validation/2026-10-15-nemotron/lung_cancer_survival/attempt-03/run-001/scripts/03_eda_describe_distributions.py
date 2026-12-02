import mlca_runtime
import pandas as pd
import numpy as np
import json

# Set seed for reproducibility
mlca_runtime.set_seed(0)

# Retrieve input paths
inputs = mlca_runtime.inputs()
lung_path = inputs['lung_cancer_survival']
proto_path = inputs['_protocol']

# Load data
df = pd.read_csv(lung_path)
proto = json.loads(proto_path.read_text())

# Extract columns from brief (provided in the problem statement)
brief = {
    "answers": {
        "aim": "Predict the recorded outcome using the declared features",
        "duration": "time",
        "event_column": "status",
        "repeated_subjects": "no",
        "target": "time",
        "unit": "One subject",
    },
    "columns": {"duration": "time", "event_column": "status", "target": "time"},
    "primary_data": "lung_cancer_survival",
    "task": {"type": "survival", "n_classes": None, "primary_metric": "c_index"},
    "excluded_columns": [],
}
duration_col = brief["columns"]["duration"]
event_col = brief["columns"]["event_column"]
target_col = brief["columns"]["target"]  # same as duration for survival

# Excluded columns from protocol
excluded = proto.get("excluded_columns", [])
# Columns to exclude from feature summary (outcome + any exclusions)
exclude_cols = set([duration_col, event_col] + excluded)

# Determine numeric and categorical columns (excluding outcome/excluded)
numeric_cols = [c for c in df.select_dtypes(include=["number"]).columns if c not in exclude_cols]
categorical_cols = [
    c
    for c in df.select_dtypes(include=["object", "category", "bool"]).columns
    if c not in exclude_cols
]

# Determine if we should group by a target class (use event status if binary/few levels)
groups = ["overall"]
if event_col in df.columns:
    uniq = df[event_col].dropna().unique()
    if 2 <= len(uniq) <= 10:  # treat as class variable
        groups += [f"{event_col}={val}" for val in sorted(uniq)]

# Prepare summary rows
rows = []

for grp in groups:
    if grp == "overall":
        sub_df = df
        val = None
    else:
        # parse group string "event_col=value"
        _, val_str = grp.split("=", 1)
        # attempt to cast to original type
        try:
            val = df[event_col].dropna().iloc[0].__class__(val_str)
        except Exception:
            val = val_str
        sub_df = df[df[event_col] == val]

    # Numeric columns statistics
    for col in numeric_cols:
        vals = sub_df[col]
        rows.append(
            {
                "variable": col,
                "type": "numeric",
                "group": grp,
                "mean": vals.mean(),
                "sd": vals.std(ddof=0),
                "min": vals.min(),
                "median": vals.median(),
                "max": vals.max(),
                "n_missing": vals.isna().sum(),
                "n_levels": np.nan,
                "top_share": np.nan,
            }
        )

    # Categorical columns statistics
    for col in categorical_cols:
        vals = sub_df[col].dropna()
        n_levels = vals.nunique()
        top_share = vals.value_counts(normalize=True).iloc[0] if len(vals) > 0 else 0
        rows.append(
            {
                "variable": col,
                "type": "categorical",
                "group": grp,
                "mean": np.nan,
                "sd": np.nan,
                "min": np.nan,
                "median": np.nan,
                "max": np.nan,
                "n_missing": sub_df[col].isna().sum(),
                "n_levels": n_levels,
                "top_share": top_share,
            }
        )

summary = pd.DataFrame(rows)

# Order columns for readability
col_order = [
    "variable",
    "type",
    "group",
    "mean",
    "sd",
    "min",
    "median",
    "max",
    "n_missing",
    "n_levels",
    "top_share",
]
summary = summary[col_order]

# Round numeric values to 4 significant digits (approximate via 4 decimal places)
numeric_fields = ["mean", "sd", "min", "median", "max", "n_missing", "top_share"]
for f in numeric_fields:
    summary[f] = summary[f].round(4)

# Save the summary table
save_path = mlca_runtime.save_table(summary, "distributions.csv")
print(f"Saved distributions.csv to {save_path}")

# Record facts
n_numeric = len(numeric_cols)
n_categorical = len(categorical_cols)
mlca_runtime.record_fact_candidate(
    key="n_numeric", value=n_numeric, unit=None, source="distributions.csv"
)
mlca_runtime.record_fact_candidate(
    key="n_categorical",
    value=n_categorical,
    unit=None,
    source="distributions.csv",
)

# Brief diagnostic output (max 5 lines)
print(f"Data shape: {df.shape}")
print(f"Numeric features: {n_numeric}")
print(f"Categorical features: {n_categorical}")
print(f"Groups summarized: {len(groups)}")
print(f"Summary rows: {len(summary)}")
