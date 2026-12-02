import pandas as pd
import json
import numpy as np

# Initialize runtime helpers
mlca_runtime.set_seed(42)

# Get input paths
inputs = mlca_runtime.inputs()
data_path = inputs["heart_disease_cleveland_uci"]
protocol_path = inputs["_protocol"]

# Load data and protocol
df = pd.read_csv(data_path)
with open(protocol_path, "r") as f:
    protocol = json.load(f)

# Extract target column from protocol brief
target_col = protocol.get("columns", {}).get("target")
if target_col is None:
    # Fallback to brief if not in protocol
    target_col = "heart_disease_binary"

# Excluded columns (none declared)
excluded = protocol.get("excluded_columns", [])
# Features to summarize (exclude target and any excluded)
features = [c for c in df.columns if c not in excluded and c != target_col]

# Determine column types
numeric_cols = []
categorical_cols = []
for col in features:
    if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
        numeric_cols.append(col)
    else:
        categorical_cols.append(col)

n_numeric = len(numeric_cols)
n_categorical = len(categorical_cols)

# Prepare summary records
records = []

# Helper to round to 4 significant digits
def round_sig(x, sig=4):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return x
    if x == 0:
        return 0.0
    return round(x, sig - int(np.floor(np.log10(abs(x)))) - 1)

# Get unique target classes (drop missing)
target_classes = sorted(df[target_col].dropna().unique())

for feat in features:
    is_num = feat in numeric_cols
    for tc in target_classes:
        subset = df[df[target_col] == tc][feat]
        missing = subset.isna().sum()
        if is_num:
            vals = subset.dropna()
            if len(vals) > 0:
                mean = vals.mean()
                sd = vals.std(ddof=0)  # population std
                minv = vals.min()
                median = vals.median()
                maxv = vals.max()
            else:
                mean = sd = minv = median = maxv = np.nan
            rec = {
                "feature": feat,
                "type": "numeric",
                "target_class": tc,
                "mean": mean,
                "sd": sd,
                "min": minv,
                "median": median,
                "max": maxv,
                "n_missing": missing,
                "n_levels": None,
                "top_level_share": None
            }
        else:
            vals = subset.dropna()
            n_levels = vals.nunique()
            if len(vals) > 0:
                top_share = vals.value_counts(normalize=True).iloc[0]
            else:
                top_share = None
            rec = {
                "feature": feat,
                "type": "categorical",
                "target_class": tc,
                "mean": None,
                "sd": None,
                "min": None,
                "median": None,
                "max": None,
                "n_missing": missing,
                "n_levels": n_levels,
                "top_level_share": top_share
            }
        records.append(rec)

summary_df = pd.DataFrame(records)

# Reorder columns for readability
col_order = [
    "feature", "type", "target_class",
    "mean", "sd", "min", "median", "max",
    "n_missing", "n_levels", "top_level_share"
]
summary_df = summary_df[col_order]

# Apply 4-significant-digit rounding to numeric columns
numeric_summary_cols = ["mean", "sd", "min", "median", "max", "n_missing", "n_levels", "top_level_share"]
for col in numeric_summary_cols:
    if col in summary_df.columns:
        summary_df[col] = summary_df[col].apply(lambda x: round_sig(x, 4))

# Save summary table
output_dir = mlca_runtime.output_dir()
saved_path = mlca_runtime.save_table(summary_df, "distributions.csv")

# Record facts about column counts
mlca_runtime.record_fact_candidate(key="n_numeric", value=n_numeric, unit=None, source="distributions.csv")
mlca_runtime.record_fact_candidate(key="n_categorical", value=n_categorical, unit=None, source="distributions.csv")

# Brief console output (max 5 lines)
print(f"Data shape: {df.shape}")
print(f"Target: {target_col}")
print(f"Numeric features: {n_numeric}, Categorical features: {n_categorical}")
print(f"Summary saved to: {saved_path.name}")
