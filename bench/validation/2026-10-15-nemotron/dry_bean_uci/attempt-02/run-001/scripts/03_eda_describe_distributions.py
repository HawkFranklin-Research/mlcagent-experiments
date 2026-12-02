import mlca_runtime
import pandas as pd
import numpy as np
import json

def main():
    mlca_runtime.set_seed(0)
    inputs = mlca_runtime.inputs()
    dry_bean_path = inputs['dry_bean_uci']
    protocol_path = inputs['_protocol']
    
    # Load data
    df = pd.read_csv(dry_bean_path)
    _ = json.loads(protocol_path.read_text())  # protocol not needed for EDA but read as required
    
    # Target column from brief
    target_col = "Class"
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in data")
    
    # Separate column types
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    
    rows = []
    
    # Overall statistics
    for col in numeric_cols:
        series = df[col]
        rows.extend([
            {"column": col, "dtype": "numeric", "stat": "mean", "value": round(series.mean(), 4), "group": "overall"},
            {"column": col, "dtype": "numeric", "stat": "sd", "value": round(series.std(ddof=0), 4), "group": "overall"},
            {"column": col, "dtype": "numeric", "stat": "min", "value": round(series.min(), 4), "group": "overall"},
            {"column": col, "dtype": "numeric", "stat": "median", "value": round(series.median(), 4), "group": "overall"},
            {"column": col, "dtype": "numeric", "stat": "max", "value": round(series.max(), 4), "group": "overall"},
            {"column": col, "dtype": "numeric", "stat": "n_missing", "value": int(series.isna().sum()), "group": "overall"},
        ])
    for col in categorical_cols:
        series = df[col].dropna()
        n_levels = series.nunique()
        top_share = round(series.value_counts(normalize=True).iloc[0] if n_levels > 0 else 0.0, 4)
        rows.extend([
            {"column": col, "dtype": "categorical", "stat": "n_levels", "value": int(n_levels), "group": "overall"},
            {"column": col, "dtype": "categorical", "stat": "top_level_share", "value": top_share, "group": "overall"},
        ])
    
    # Per-target-class statistics (numeric only)
    for cls in df[target_col].dropna().unique():
        sub = df[df[target_col] == cls]
        for col in numeric_cols:
            series = sub[col]
            rows.extend([
                {"column": col, "dtype": "numeric", "stat": "mean", "value": round(series.mean(), 4), "group": cls},
                {"column": col, "dtype": "numeric", "stat": "sd", "value": round(series.std(ddof=0), 4), "group": cls},
                {"column": col, "dtype": "numeric", "stat": "min", "value": round(series.min(), 4), "group": cls},
                {"column": col, "dtype": "numeric", "stat": "median", "value": round(series.median(), 4), "group": cls},
                {"column": col, "dtype": "numeric", "stat": "max", "value": round(series.max(), 4), "group": cls},
                {"column": col, "dtype": "numeric", "stat": "n_missing", "value": int(series.isna().sum()), "group": cls},
            ])
    
    summary_df = pd.DataFrame(rows)
    # Ensure limited size
    if len(summary_df) > 50:
        summary_df = summary_df.head(50)
    
    # Save summary
    mlca_runtime.save_table(summary_df, "distributions.csv")
    
    # Record facts
    n_numeric = len(numeric_cols)
    n_categorical = len(categorical_cols)
    mlca_runtime.record_fact_candidate(key="n_numeric", value=n_numeric, source="distributions.csv")
    mlca_runtime.record_fact_candidate(key="n_categorical", value=n_categorical, source="distributions.csv")
    
    # Brief console output
    print(f"Data shape: {df.shape}")
    print(f"Numeric columns: {n_numeric}, Categorical columns: {n_categorical}")

if __name__ == "__main__":
    main()
