import mlca_runtime
import pandas as pd
import json
import numpy as np

# Set seed for reproducibility (optional for EDA)
mlca_runtime.set_seed(42)

# Retrieve input paths
inputs = mlca_runtime.inputs()
data_path = inputs["breast_cancer_diagnostic_uci"]
protocol_path = inputs["_protocol"]

# Load data and protocol
df = pd.read_csv(data_path)
protocol = json.loads(protocol_path.read_text())

# Identify target column from brief/protocol
target_col = "Diagnosis"  # as given in brief and protocol
# Features: all columns except excluded (none) and target
feature_cols = [c for c in df.columns if c != target_col]

# Determine column types
numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df[feature_cols].select_dtypes(exclude=[np.number]).columns.tolist()

n_numeric = len(numeric_cols)
n_categorical = len(categorical_cols)

# Prepare list for summary rows
summary_rows = []

# Helper to add rows
def add_rows(col, dtype, stats_dict, class_label="overall"):
    for stat_name, val in stats_dict.items():
        summary_rows.append({
            "column": col,
            "dtype": dtype,
            "statistic": stat_name,
            "class": class_label,
            "value": val
        })

# Overall numeric statistics
for col in numeric_cols:
    series = df[col]
    stats = {
        "mean": float(series.mean()),
        "sd": float(series.std(ddof=0)),
        "min": float(series.min()),
        "median": float(series.median()),
        "max": float(series.max()),
        "n_missing": int(series.isna().sum())
    }
    add_rows(col, "numeric", stats, class_label="overall")

# Overall categorical statistics
for col in categorical_cols:
    series = df[col].dropna()
    if series.empty:
        n_levels = 0
        top_share = 0.0
    else:
        n_levels = series.nunique()
        top_share = series.value_counts(normalize=True).iloc[0]
    stats = {
        "n_levels": int(n_levels),
        "top_level_share": float(top_share)
    }
    add_rows(col, "categorical", stats, class_label="overall")

# Per-target-class statistics (only if useful)
if target_col in df.columns:
    target_vals = df[target_col].dropna().unique()
    for cls in target_vals:
        sub_df = df[df[target_col] == cls]
        # Numeric per class
        for col in numeric_cols:
            series = sub_df[col]
            if series.empty:
                continue
            stats = {
                "mean": float(series.mean()),
                "sd": float(series.std(ddof=0)),
                "min": float(series.min()),
                "median": float(series.median()),
                "max": float(series.max()),
                "n_missing": int(series.isna().sum())
            }
            add_rows(col, "numeric", stats, class_label=str(cls))
        # Categorical per class
        for col in categorical_cols:
            series = sub_df[col].dropna()
            if series.empty:
                continue
            n_levels = series.nunique()
            top_share = series.value_counts(normalize=True).iloc[0] if not series.empty else 0.0
            stats = {
                "n_levels": int(n_levels),
                "top_level_share": float(top_share)
            }
            add_rows(col, "categorical", stats, class_label=str(cls))

# Build summary DataFrame
summary_df = pd.DataFrame(summary_rows, columns=[
    "column", "dtype", "statistic", "class", "value"
])

# Round numeric values to 4 significant digits for readability
def round_val(x):
    if isinstance(x, float):
        return round(x, 4 - int(np.floor(np.log10(abs(x)))) - 1) if x != 0 else 0.0
    return x

summary_df["value"] = summary_df["value"].apply(round_val)

# Save summary table
mlca_runtime.save_table(summary_df, "distributions.csv")

# Record facts
mlca_runtime.record_fact_candidate("n_numeric", n_numeric, source="distributions.csv")
mlca_runtime.record_fact_candidate("n_categorical", n_categorical, source="distributions.csv")

# Brief console output (max 5 short lines)
print(f"Loaded data shape: {df.shape}")
print(f"Numeric columns: {n_numeric}")
print(f"Categorical columns: {n_categorical}")
print(f"Target classes: {df[target_col].nunique() if target_col in df.columns else 0}")
print("Summary saved to distributions.csv")
