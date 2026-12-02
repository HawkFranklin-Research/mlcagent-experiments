import mlca_runtime
import pandas as pd
import numpy as np
import json

def main():
    mlca_runtime.set_seed(0)

    # Load inputs
    data_path = mlca_runtime.inputs()["gbsg2_breast_cancer_survival"]
    proto_path = mlca_runtime.inputs()["_protocol"]

    df = pd.read_csv(data_path)
    protocol = json.loads(proto_path.read_text())
    brief = protocol.get("brief", {})

    # Outcome columns from brief/protocol
    target_col = brief.get("columns", {}).get("target")
    event_col = brief.get("columns", {}).get("event_column")
    if target_col is None:
        target_col = protocol.get("task", {}).get("target")
    if event_col is None:
        event_col = protocol.get("task", {}).get("event_column")

    # Determine column types
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    # Prepare summary rows
    summary_rows = []

    # Helper to compute top-level share
    def top_level_share(series):
        if series.dropna().empty:
            return np.nan
        freq = series.value_counts(normalize=True)
        return float(freq.iloc[0])

    # If target is categorical, we could add grouping; skip otherwise
    group_cols = []
    if target_col and target_col in df.columns and df[target_col].dtype == "object":
        # treat as class grouping
        group_cols = [target_col]

    # Function to add stats for a subset (maybe grouped)
    def add_stats(subdf, group_label=None):
        for col in numeric_cols:
            if col not in subdf.columns:
                continue
            vals = subdf[col]
            row = {
                "column": col,
                "dtype": str(vals.dtype),
                "group": group_label if group_label is not None else "overall",
                "type": "numeric",
                "mean": float(vals.mean()) if not vals.isna().all() else np.nan,
                "sd": float(vals.std(ddof=0)) if not vals.isna().all() else np.nan,
                "min": float(vals.min()) if not vals.isna().all() else np.nan,
                "median": float(vals.median()) if not vals.isna().all() else np.nan,
                "max": float(vals.max()) if not vals.isna().all() else np.nan,
                "n_missing": int(vals.isna().sum()),
                "n_levels": np.nan,
                "top_level_share": np.nan,
            }
            summary_rows.append(row)
        for col in categorical_cols:
            if col not in subdf.columns:
                continue
            vals = subdf[col]
            row = {
                "column": col,
                "dtype": str(vals.dtype),
                "group": group_label if group_label is not None else "overall",
                "type": "categorical",
                "mean": np.nan,
                "sd": np.nan,
                "min": np.nan,
                "median": np.nan,
                "max": np.nan,
                "n_missing": int(vals.isna().sum()),
                "n_levels": int(vals.nunique()),
                "top_level_share": top_level_share(vals),
            }
            summary_rows.append(row)

    # Overall stats
    add_stats(df, group_label="overall")

    # Per-class stats if applicable
    if group_cols:
        for gval, subdf in df.groupby(group_cols[0]):
            add_stats(subdf, group_label=str(gval))

    summary_df = pd.DataFrame(summary_rows)

    # Reorder columns for readability
    cols_order = ["column", "dtype", "group", "type",
                  "mean", "sd", "min", "median", "max",
                  "n_missing", "n_levels", "top_level_share"]
    summary_df = summary_df[cols_order]

    # Save output
    out_dir = mlca_runtime.output_dir()
    save_path = out_dir / "distributions.csv"
    # Use save_table helper
    mlca_runtime.save_table(summary_df, "distributions.csv")

    # Record facts
    n_numeric = len(numeric_cols)
    n_categorical = len(categorical_cols)
    mlca_runtime.record_fact_candidate(key="n_numeric", value=n_numeric, unit=None, source="distributions.csv")
    mlca_runtime.record_fact_candidate(key="n_categorical", value=n_categorical, unit=None, source="distributions.csv")

    # Minimal prints
    print(f"Loaded data shape: {df.shape}")
    print(f"Numeric columns: {n_numeric}, Categorical columns: {n_categorical}")
    print(f"Saved summary to: {save_path}")

if __name__ == "__main__":
    main()
