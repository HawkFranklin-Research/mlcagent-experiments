import mlca_runtime
import pandas as pd
import json

# Retrieve inputs
inputs = mlca_runtime.inputs()
data_path = inputs["adult_census_uci"]
protocol_path = inputs["_protocol"]

# Load data
df = pd.read_csv(data_path)

# Load protocol
protocol = json.loads(protocol_path.read_text())

# Extract brief information (provided in the problem statement)
brief = {
    "answers": {"aim": "Predict the recorded outcome using the declared features",
                "repeated_subjects": "no",
                "target": "income",
                "unit": "One subject"},
    "columns": {"target": "income"},
    "primary_data": "adult_census_uci",
    "task": {"type": "binary", "n_classes": 2, "primary_metric": "roc_auc"},
    "excluded_columns": ["marital-status"]
}
target_col = brief["columns"]["target"]
excluded_cols = brief["excluded_columns"]

# Determine feature columns (exclude target and excluded columns)
feature_cols = [c for c in df.columns if c not in excluded_cols and c != target_col]

# Separate numeric and categorical columns
numeric_cols = df[feature_cols].select_dtypes(include=["number"]).columns.tolist()
categorical_cols = df[feature_cols].select_dtypes(include=["object", "category"]).columns.tolist()

n_numeric = len(numeric_cols)
n_categorical = len(categorical_cols)

# Prepare summary rows
rows = []

def add_summary(col, subset_df, class_label):
    if col in numeric_cols:
        vals = subset_df[col]
        rows.append({
            "variable": col,
            "target_class": class_label,
            "metric": "mean",
            "value": round(vals.mean(), 6)
        })
        rows.append({
            "variable": col,
            "target_class": class_label,
            "metric": "sd",
            "value": round(vals.std(ddof=0), 6)
        })
        rows.append({
            "variable": col,
            "target_class": class_label,
            "metric": "min",
            "value": round(vals.min(), 6)
        })
        rows.append({
            "variable": col,
            "target_class": class_label,
            "metric": "median",
            "value": round(vals.median(), 6)
        })
        rows.append({
            "variable": col,
            "target_class": class_label,
            "metric": "max",
            "value": round(vals.max(), 6)
        })
        rows.append({
            "variable": col,
            "target_class": class_label,
            "metric": "n_missing",
            "value": int(vals.isna().sum())
        })
    else:  # categorical
        vals = subset_df[col]
        n_levels = vals.nunique()
        top_share = (
            vals.value_counts(normalize=True).iloc[0]
            if not vals.dropna().empty else 0.0
        )
        rows.append({
            "variable": col,
            "target_class": class_label,
            "metric": "n_levels",
            "value": int(n_levels)
        })
        rows.append({
            "variable": col,
            "target_class": class_label,
            "metric": "top_level_share",
            "value": round(top_share, 6)
        })

# Overall summary (target_class = 'overall')
for col in numeric_cols + categorical_cols:
    add_summary(col, df, "overall")

# Per-target-class summary
if target_col in df.columns:
    target_vals = df[target_col].dropna().unique()
    for tv in target_vals:
        class_label = str(tv)
        subset = df[df[target_col] == tv]
        for col in numeric_cols + categorical_cols:
            add_summary(col, subset, class_label)

# Build summary DataFrame
summary_df = pd.DataFrame(rows, columns=["variable", "target_class", "metric", "value"])

# Save distributions.csv
output_dir = mlca_runtime.output_dir()
save_path = mlca_runtime.save_table(summary_df, "distributions.csv")

# Record facts
mlca_runtime.record_fact_candidate(
    key="n_numeric",
    value=n_numeric,
    source="distributions.csv"
)
mlca_runtime.record_fact_candidate(
    key="n_categorical",
    value=n_categorical,
    source="distributions.csv"
)

# Optional brief output (counts)
print(f"Loaded data shape: {df.shape}")
print(f"Numeric columns: {n_numeric}, Categorical columns: {n_categorical}")
print(f"Saved summary to {save_path.name}")
