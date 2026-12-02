import mlca_runtime
import pandas as pd
import numpy as np
import json

def _sigfig(x, sig=4):
    if pd.isna(x) or x == 0:
        return x
    return round(x, sig - int(np.floor(np.log10(abs(x)))) - 1)

def main():
    mlca_runtime.set_seed(42)
    inputs = mlca_runtime.runtime.inputs() if hasattr(mlca_runtime, 'runtime') else mlca_runtime.inputs()
    dry_bean_path = inputs["dry_bean_uci"]
    protocol_path = inputs["_protocol"]

    df = pd.read_csv(dry_bean_path)
    with open(protocol_path, 'r') as f:
        protocol = json.load(f)

    # Determine target column from protocol
    outcome_cols = protocol.get("outcome_columns", [])
    target_col = outcome_cols[0] if outcome_cols else "Class"
    excluded = set(protocol.get("excluded_columns", []))

    # Features: all columns except target and excluded
    feature_cols = [c for c in df.columns if c != target_col and c not in excluded]

    # Separate numeric and categorical
    numeric_cols = []
    categorical_cols = []
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    rows = []
    class_values = [None] + list(df[target_col].dropna().unique())

    for feat in feature_cols:
        is_num = feat in numeric_cols
        for cls in class_values:
            subset = df if cls is None else df[df[target_col] == cls]
            if is_num:
                mean = _sigfig(subset[feat].mean())
                std = _sigfig(subset[feat].std(ddof=0))
                minv = _sigfig(subset[feat].min())
                median = _sigfig(subset[feat].median())
                maxv = _sigfig(subset[feat].max())
                n_missing = _sigfig(subset[feat].isna().sum())
                n_levels = np.nan
                top_share = np.nan
            else:
                vc = subset[feat].value_counts(dropna=False)
                n_levels = len(vc)
                top_share = _sigfig(vc.iloc[0] / len(subset) if len(subset) > 0 else np.nan)
                mean = std = minv = median = maxv = n_missing = np.nan
            rows.append({
                "feature": feat,
                "class": "" if cls is None else cls,
                "dtype": "numeric" if is_num else "categorical",
                "mean": mean,
                "std": std,
                "min": minv,
                "median": median,
                "max": maxv,
                "n_missing": n_missing,
                "n_levels": n_levels,
                "top_share": top_share
            })

    summary = pd.DataFrame(rows)
    # Reorder columns for readability
    summary = summary[
        ["feature", "class", "dtype",
         "mean", "std", "min", "median", "max",
         "n_missing", "n_levels", "top_share"]
    ]

    # Save distributions.csv
    saved_path = mlca_runtime.save_table(summary, name="distributions.csv", caption="Feature distributions")

    # Record facts
    n_numeric = len(numeric_cols)
    n_categorical = len(categorical_cols)
    mlca_runtime.record_fact_candidate(key="n_numeric", value=n_numeric, source="distributions.csv")
    mlca_runtime.record_fact_candidate(key="n_categorical", value=n_categorical, source="distributions.csv")

    # Brief diagnostics (max 5 lines)
    print(f"Rows: {df.shape[0]}, Features: {len(feature_cols)}")
    print(f"Numeric: {n_numeric}, Categorical: {n_categorical}")

if __name__ == "__main__":
    main()
