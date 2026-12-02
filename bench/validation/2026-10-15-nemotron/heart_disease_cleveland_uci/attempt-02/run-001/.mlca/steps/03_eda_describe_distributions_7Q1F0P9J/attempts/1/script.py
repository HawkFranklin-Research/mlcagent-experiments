import mlca_runtime
import pandas as pd
import numpy as np
import json

# Brief as provided in the prompt
brief = {
    "answers": {
        "aim": "Predict the recorded outcome using the declared features",
        "repeated_subjects": "no",
        "target": "heart_disease_binary",
        "unit": "One subject"
    },
    "columns": {
        "target": "heart_disease_binary"
    },
    "primary_data": "heart_disease_cleveland_uci",
    "task": {
        "type": "binary",
        "n_classes": 2,
        "primary_metric": "roc_auc"
    },
    "excluded_columns": []
}

def _format_sig4(x):
    """Format a number to 4 significant digits, return empty string for NaN."""
    if pd.isna(x):
        return ""
    return format(x, ".4g")

def main():
    # Obtain input paths
    inputs = mlca_runtime.inputs()
    data_path = inputs["heart_disease_cleveland_uci"]
    protocol_path = inputs["_protocol"]

    # Load data and protocol
    df = pd.read_csv(data_path)
    with open(protocol_path, "r") as f:
        protocol = json.load(f)

    # Target column from brief (could also be cross‑checked with protocol)
    target_col = brief["columns"]["target"]
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in data.")

    # Separate features (exclude target)
    features = df.drop(columns=[target_col])

    # Identify column types
    numeric_cols = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = features.select_dtypes(include=["object", "category"]).columns.tolist()

    n_numeric = len(numeric_cols)
    n_categorical = len(categorical_cols)

    # Target class values for grouping
    target_vals = df[target_col].dropna().unique()
    target_classes = ["overall"] + [str(v) for v in target_vals]

    rows = []

    # Helper to compute stats for a series
    def _numeric_stats(series):
        missing = series.isna().sum()
        if series.dropna().empty:
            return {
                "n_missing": missing,
                "mean": np.nan,
                "std": np.nan,
                "min": np.nan,
                "median": np.nan,
                "max": np.nan
            }
        return {
            "n_missing": missing,
            "mean": series.mean(),
            "std": series.std(ddof=0),
            "min": series.min(),
            "median": series.median(),
            "max": series.max()
        }

    def _categorical_stats(series):
        missing = series.isna().sum()
        non_miss = series.dropna()
        if non_miss.empty:
            return {
                "n_missing": missing,
                "n_levels": np.nan,
                "top_share": np.nan
            }
        n_levels = non_miss.nunique()
        top_share = non_miss.value_counts(normalize=True, dropna=True).iloc[0]
        return {
            "n_missing": missing,
            "n_levels": n_levels,
            "top_share": top_share
        }

    # Process numeric columns
    for col in numeric_cols:
        series_all = features[col]
        stats_all = _numeric_stats(series_all)
        for tc in target_classes:
            if tc == "overall":
                sub_series = series_all
            else:
                # Find original value corresponding to tc string
                val = [v for v in target_vals if str(v) == tc][0]
                sub_series = df.loc[df[target_col] == val, col]
            stats = _numeric_stats(sub_series)
            rows.append({
                "column_name": col,
                "dtype": "numeric",
                "target_class": tc,
                "mean": stats["mean"],
                "sd": stats["std"],
                "min": stats["min"],
                "median": stats["median"],
                "max": stats["max"],
                "n_missing": stats["n_missing"],
                "n_levels": np.nan,
                "top_level_share": np.nan
            })

    # Process categorical columns
    for col in categorical_cols:
        series_all = features[col]
        cat_all = _categorical_stats(series_all)
        for tc in target_classes:
            if tc == "overall":
                sub_series = series_all
            else:
                val = [v for v in target_vals if str(v) == tc][0]
                sub_series = df.loc[df[target_col] == val, col]
            cat = _categorical_stats(sub_series)
            rows.append({
                "column_name": col,
                "dtype": "categorical",
                "target_class": tc,
                "mean": np.nan,
                "sd": np.nan,
                "min": np.nan,
                "median": np.nan,
                "max": np.nan,
                "n_missing": cat["n_missing"],
                "n_levels": cat["n_levels"],
                "top_level_share": cat["top_share"]
            })

    summary_df = pd.DataFrame(rows)

    # Format numeric columns to 4 significant digits
    float_cols = ["mean", "sd", "min", "median", "max", "n_levels", "top_level_share"]
    for c in float_cols:
        summary_df[c] = summary_df[c].apply(_format_sig4)
    # Ensure n_missing is integer string without decimal
    summary_df["n_missing"] = summary_df["n_missing"].astype(int).astype(str)

    # Save distributions.csv
    mlca_runtime.save_table(summary_df, "distributions.csv")

    # Record facts
    mlca_runtime.record_fact_candidate(key="n_numeric", value=n_numeric, unit="", source="distributions.csv")
    mlca_runtime.record_fact_candidate(key="n_categorical", value=n_categorical, unit="", source="distributions.csv")

    # Brief console output
    print(f"Dataset shape: {df.shape}")
    print(f"Numeric features: {n_numeric}, Categorical: {n_categorical}")
    print("Saved distributions.csv")

if __name__ == "__main__":
    main()
