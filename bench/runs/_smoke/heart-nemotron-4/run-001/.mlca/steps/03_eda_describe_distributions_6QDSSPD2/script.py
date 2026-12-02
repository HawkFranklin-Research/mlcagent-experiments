import mlca_runtime
import pandas as pd
import json
import numpy as np

# Set seed for reproducibility
mlca_runtime.set_seed(0)

# Obtain input paths
inputs = mlca_runtime.inputs()
csv_path = inputs["heart_disease_cleveland_uci"]
json_path = inputs["_protocol"]

# Load data and protocol
df = pd.read_csv(csv_path)
with open(json_path, 'r') as f:
    protocol = json.load(f)

# Extract protocol info
task_info = protocol.get('task', {})
target_col = task_info.get('target', 'heart_disease_binary')
primary_metric = task_info.get('primary_metric', 'roc_auc')
excluded_cols = set(protocol.get('excluded_columns', []))

# Features: all columns except target and excluded
feature_cols = [c for c in df.columns if c != target_col and c not in excluded_cols]

# Identify numeric and categorical columns
numeric_cols = df[feature_cols].select_dtypes(include=['number']).columns.tolist()
categorical_cols = df[feature_cols].select_dtypes(exclude=['number']).columns.tolist()

n_numeric = len(numeric_cols)
n_categorical = len(categorical_cols)

# Prepare summary records
records = []
classes = [('overall', df)]
if target_col in df.columns:
    class_vals = df[target_col].dropna().unique()
    for val in class_vals:
        subclass = df[df[target_col] == val]
        classes.append((str(val), subclass))

for col in numeric_cols:
    for class_label, subdf in classes:
        series = subdf[col].dropna()
        if series.empty:
            mean_val = median_val = std_val = min_val = max_val = np.nan
            missing = subdf[col].shape[0]
        else:
            mean_val = float(series.mean())
            median_val = float(series.median())
            std_val = float(series.std(ddof=0))
            min_val = float(series.min())
            max_val = float(series.max())
            missing = subdf[col].isna().sum()
        stats = [
            ('mean', mean_val),
            ('sd', std_val),
            ('min', min_val),
            ('median', median_val),
            ('max', max_val),
            ('n_missing', missing)
        ]
        for stat_name, val in stats:
            records.append({
                'column': col,
                'statistic': stat_name,
                'class': class_label,
                'value': val
            })

for col in categorical_cols:
    for class_label, subdf in classes:
        series = subdf[col].dropna()
        if series.empty:
            n_levels = 0
            top_share = 0.0
        else:
            n_levels = series.nunique()
            vc = series.value_counts(normalize=True)
            top_share = float(vc.iloc[0]) if not vc.empty else 0.0
        stats = [
            ('n_levels', n_levels),
            ('top_level_share', top_share)
        ]
        for stat_name, val in stats:
            records.append({
                'column': col,
                'statistic': stat_name,
                'class': class_label,
                'value': val
            })

# Build summary DataFrame
summary_df = pd.DataFrame(records)

# Round numeric values to 4 significant digits
def to_4sig(x):
    if isinstance(x, (float, np.floating)):
        return float(f"{x:.4g}")
    return x

summary_df['value'] = summary_df['value'].apply(to_4sig)

# Save summary table
output_dir = mlca_runtime.output_dir()
save_path = mlca_runtime.save_table(summary_df, "distributions.csv")
# Record facts
mlca_runtime.record_fact_candidate("n_numeric", n_numeric, source="distributions.csv")
mlca_runtime.record_fact_candidate("n_categorical", n_categorical, source="distributions.csv")

# Brief diagnostic output (max 5 lines)
print(f"Rows: {df.shape[0]}, Cols: {df.shape[1]}")
print(f"Numeric cols: {n_numeric}")
print(f"Categorical cols: {n_categorical}")
print(f"Target classes: {df[target_col].nunique() if target_col in df.columns else 0}")
print("EDA summary saved.")
