import mlca_runtime
import pandas as pd
import numpy as np
import json

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()
protocol_path = inputs["_protocol"]
data_path = inputs["adult_census_uci"]

# Load protocol JSON
with open(protocol_path, "r") as f:
    protocol = json.load(f)

# Load data CSV
df = pd.read_csv(data_path)

# Determine target column from brief and protocol
target_col = "income"  # as given in brief
# Optionally verify with protocol outcome columns if present
# outcome_cols = protocol.get("outcome_columns", [])
# if outcome_cols:
#     target_col = outcome_cols[0]

# Excluded columns from protocol
excluded_cols = set(protocol.get("excluded_columns", []))

# Feature columns: all except target and excluded
feature_cols = [c for c in df.columns if c != target_col and c not in excluded_cols]

# Separate numeric and categorical features
numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df[feature_cols].select_dtypes(exclude=[np.number]).columns.tolist()

# Prepare to collect summary rows
rows = []

def add_numeric_stats(col, subdf, class_label):
    rows.append({
        "feature": col,
        "class": class_label,
        "statistic": "mean",
        "value": float(subdf[col].mean(skipna=True))
    })
    rows.append({
        "feature": col,
        "class": class_label,
        "statistic": "sd",
        "value": float(subdf[col].std(skipna=True))
    })
    rows.append({
        "feature": col,
        "class": class_label,
        "statistic": "min",
        "value": float(subdf[col].min(skipna=True))
    })
    rows.append({
        "feature": col,
        "class": class_label,
        "statistic": "median",
        "value": float(subdf[col].median(skipna=True))
    })
    rows.append({
        "feature": col,
        "class": class_label,
        "statistic": "max",
        "value": float(subdf[col].max(skipna=True))
    })
    rows.append({
        "feature": col,
        "class": class_label,
        "statistic": "n_missing",
        "value": int(subdf[col].isna().sum())
    })

def add_categorical_stats(col, subdf, class_label):
    # n_levels
    nunique = subdf[col].nunique(dropna=True)
    rows.append({
        "feature": col,
        "class": class_label,
        "statistic": "n_levels",
        "value": int(nunique)
    })
    # top-level share
    vc = subdf[col].value_counts(dropna=True)
    if len(vc) > 0:
        share = vc.iloc[0] / len(subdf)
    else:
        share = 0.0
    rows.append({
        "feature": col,
        "class": class_label,
        "statistic": "top_level_share",
        "value": float(share)
    })

# Determine classes for grouping
classes = [None] + list(df[target_col].dropna().unique())

# Compute statistics
for col in numeric_cols:
    for cls in classes:
        if cls is None:
            subdf = df
            class_label = "overall"
        else:
            subdf = df[df[target_col] == cls]
            class_label = str(cls)
        if len(subdf) == 0:
            continue
        add_numeric_stats(col, subdf, class_label)

for col in categorical_cols:
    for cls in classes:
        if cls is None:
            subdf = df
            class_label = "overall"
        else:
            subdf = df[df[target_col] == cls]
            class_label = str(cls)
        if len(subdf) == 0:
            continue
        add_categorical_stats(col, subdf, class_label)

# Build summary DataFrame
summary_df = pd.DataFrame(rows)

# Save the summary table
mlca_runtime.save_table(summary_df, "distributions.csv")

# Record facts about numbers of numeric and categorical columns
n_numeric = len(numeric_cols)
n_categorical = len(categorical_cols)
mlca_runtime.record_fact_candidate("n_numeric", n_numeric, unit=None, source="distributions.csv")
mlca_runtime.record_fact_candidate("n_categorical", n_categorical, unit=None, source="distributions.csv")

# Brief diagnostic output (max 5 short lines)
print(f"Features: {len(feature_cols)} ({n_numeric} numeric, {n_categorical} categorical)")
print(f"Rows: {len(df)}")
print(f"Target classes: {df[target_col].nunique()}")
print(f"Saved distributions.csv with {len(summary_df)} summary rows")
