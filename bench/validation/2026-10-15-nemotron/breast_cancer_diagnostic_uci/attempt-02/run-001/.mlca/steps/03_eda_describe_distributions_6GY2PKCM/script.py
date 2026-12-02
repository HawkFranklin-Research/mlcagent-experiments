import mlca_runtime
import pandas as pd
import numpy as np
import json

# Set seed for reproducibility
mlca_runtime.set_seed(0)

# Obtain input paths
inputs = mlca_runtime.inputs()
data_path = inputs["breast_cancer_diagnostic_uci"]
proto_path = inputs["_protocol"]

# Load data
df = pd.read_csv(data_path)

# Load protocol to get target column (fallback to brief info)
proto_json = json.loads(proto_path.read_text())
target_col = proto_json.get("target") or proto_json.get("outcome_column") or (
    proto_json.get("outcome_columns", [None])[0]
) or "Diagnosis"

# Ensure target column exists
if target_col not in df.columns:
    raise ValueError(f"Target column '{target_col}' not found in data.")

# Identify column types
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
# Exclude target from numeric if it happened to be numeric (unlikely)
if target_col in numeric_cols:
    numeric_cols.remove(target_col)

categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
# Ensure target is considered categorical if object
if target_col in df.columns and df[target_col].dtype == "object" and target_col not in categorical_cols:
    categorical_cols.append(target_col)
# Remove target from categorical if we want to treat it separately? We'll keep it.

# Helper to format numbers to 4 significant digits
def fmt_4sig(val):
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    # For NaN or inf, return as is
    if not np.isfinite(val):
        return str(val)
    return format(val, ".4g")

rows = []

# Overall group label
overall_label = "overall"
class_labels = [overall_label] + sorted(df[target_col].dropna().unique().astype(str).tolist())

for col in df.columns:
    col_type = "numeric" if col in numeric_cols else "categorical"
    for grp in class_labels:
        if grp == overall_label:
            sub = df[col]
        else:
            sub = df[df[target_col].astype(str) == grp][col]

        if col_type == "numeric":
            missing = sub.isna().sum()
            mean = sub.mean()
            std = sub.std(ddof=0)
            minv = sub.min()
            median = sub.median()
            maxv = sub.max()
            stats = [
                ("n_missing", missing),
                ("mean", mean),
                ("sd", std),
                ("min", minv),
                ("median", median),
                ("max", maxv),
            ]
            for stat_name, val in stats:
                rows.append(
                    {
                        "variable": col,
                        "type": col_type,
                        "group": grp,
                        "statistic": stat_name,
                        "value": fmt_4sig(val),
                    }
                )
        else:  # categorical
            # Drop NA for level counts
            sub_nonnull = sub.dropna()
            n_levels = sub_nonnull.nunique()
            if sub_nonnull.shape[0] == 0:
                top_share = 0.0
            else:
                top_share = sub_nonnull.value_counts().iloc[0] / sub_nonnull.shape[0]
            stats = [("n_levels", n_levels), ("top_level_share", top_share)]
            for stat_name, val in stats:
                rows.append(
                    {
                        "variable": col,
                        "type": col_type,
                        "group": grp,
                        "statistic": stat_name,
                        "value": fmt_4sig(val),
                    }
                )

summary_df = pd.DataFrame(
    rows, columns=["variable", "type", "group", "statistic", "value"]
)

# Save summary table
saved_path = mlca_runtime.save_table(summary_df, name="distributions.csv", caption="Summary statistics")

# Record facts from the saved file
n_numeric = len(numeric_cols)
n_categorical = len(categorical_cols)
mlca_runtime.record_fact_candidate(
    key="n_numeric", value=n_numeric, unit=None, source="distributions.csv"
)
mlca_runtime.record_fact_candidate(
    key="n_categorical", value=n_categorical, unit=None, source="distributions.csv"
)

# Optional brief console output (within 5 lines)
print(f"Data shape: {df.shape}")
print(f"Numeric columns: {n_numeric}")
print(f"Categorical columns: {n_categorical}")
print(f"Target column: {target_col}")
print(f"Saved summary to: {saved_path.name}")
