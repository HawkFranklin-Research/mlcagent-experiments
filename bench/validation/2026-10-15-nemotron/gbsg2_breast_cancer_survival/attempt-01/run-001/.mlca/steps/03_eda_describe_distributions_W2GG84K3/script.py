import mlca_runtime
import pandas as pd
import json
import numpy as np

# Set seed for reproducibility
mlca_runtime.set_seed(0)

# Obtain input paths
inputs = mlca_runtime.inputs()
csv_path = inputs["gbsg2_breast_cancer_survival"]
json_path = inputs["_protocol"]

# Load data
df = pd.read_csv(csv_path)
with open(json_path, "r") as f:
    protocol = json.load(f)

# Brief information (not strictly needed for EDA but kept for compliance)
brief = {
    "answers": {
        "aim": "Predict the recorded outcome using the declared features",
        "duration": "time",
        "event_column": "cens",
        "repeated_subjects": "no",
        "target": "time",
        "unit": "One subject"
    },
    "columns": {
        "duration": "time",
        "event_column": "cens",
        "target": "time"
    },
    "primary_data": "gbsg2_breast_cancer_survival",
    "task": {
        "type": "survival",
        "n_classes": None,
        "primary_metric": "c_index"
    },
    "excluded_columns": []
}

# Identify numeric and categorical columns
numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

# Prepare summary rows
rows = []

# Determine grouping column (target class) if useful
group_col = brief["columns"]["event_column"]  # 'cens'
if group_col in df.columns:
    groups = [None] + sorted(df[group_col].dropna().unique().tolist())
else:
    groups = [None]

for grp in groups:
    grp_label = "overall" if grp is None else str(grp)
    sub_df = df if grp is None else df[df[group_col] == grp]
    # Numeric columns
    for col in numeric_cols:
        vals = sub_df[col]
        mean = vals.mean()
        std = vals.std(ddof=0)
        mn = vals.min()
        median = vals.median()
        mx = vals.max()
        n_missing = vals.isna().sum()
        row = {
            "variable": col,
            "cens_class": grp_label,
            "dtype": "numeric",
            "mean": mean,
            "sd": std,
            "min": mn,
            "median": median,
            "max": mx,
            "n_missing": n_missing,
            "n_levels": np.nan,
            "top_level_share": np.nan
        }
        rows.append(row)
    # Categorical columns
    for col in categorical_cols:
        vals = sub_df[col].dropna()
        n_levels = vals.nunique()
        top_share = (
            vals.value_counts(normalize=True).iloc[0] if not vals.empty else np.nan
        )
        row = {
            "variable": col,
            "cens_class": grp_label,
            "dtype": "categorical",
            "mean": np.nan,
            "sd": np.nan,
            "min": np.nan,
            "median": np.nan,
            "max": np.nan,
            "n_missing": sub_df[col].isna().sum(),
            "n_levels": n_levels,
            "top_level_share": top_share
        }
        rows.append(row)

summary_df = pd.DataFrame(rows)

# Function to format numbers to 4 significant digits
def fmt_4sig(x):
    if pd.isna(x):
        return np.nan
    return float(f"{x:.4g}")

# Apply formatting to numeric columns
format_cols = ["mean", "sd", "min", "median", "max", "n_missing", "n_levels", "top_level_share"]
for col in format_cols:
    if col in summary_df.columns:
        summary_df[col] = summary_df[col].apply(fmt_4sig)

# Save summary table
output_path = mlca_runtime.save_table(summary_df, "distributions.csv", caption="Summary statistics")

# Record facts
n_numeric = len(numeric_cols)
n_categorical = len(categorical_cols)
mlca_runtime.record_fact_candidate(
    key="n_numeric",
    value=n_numeric,
    unit=None,
    source="distributions.csv"
)
mlca_runtime.record_fact_candidate(
    key="n_categorical",
    value=n_categorical,
    unit=None,
    source="distributions.csv"
)

# Optional brief prints (kept under 5 lines)
print(f"Loaded data shape: {df.shape}")
print(f"Numeric columns: {n_numeric}, Categorical columns: {n_categorical}")
print(f"Saved summary to: {output_path.name}")
