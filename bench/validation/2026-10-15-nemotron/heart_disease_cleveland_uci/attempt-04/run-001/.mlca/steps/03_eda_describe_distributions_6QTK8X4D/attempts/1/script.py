import mlca_runtime
import pandas as pd
import json
import numpy as np

def main():
    # Set seed for reproducibility
    mlca_runtime.set_seed(0)

    # Obtain input paths
    inputs = mlca_runtime.inputs()
    data_path = inputs["heart_disease_cleveland_uci"]
    protocol_path = inputs["_protocol"]

    # Load data
    df = pd.read_csv(data_path)

    # Load protocol (not strictly needed for EDA but required to read)
    _ = json.loads(protocol_path.read_text())

    # Determine target column from brief (hard‑coded as per specification)
    target_col = "heart_disease_binary"
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in data.")

    # Separate feature columns
    feature_cols = [c for c in df.columns if c != target_col]

    # Identify numeric and categorical columns
    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df[feature_cols].select_dtypes(exclude=[np.number]).columns.tolist()

    # Prepare list to hold summary rows
    rows = []

    # Helper to add rows for a given column and subset mask
    def add_stats(col_name, series, mask=None):
        if mask is not None:
            series = series[mask]
        # Compute stats depending on dtype
        if pd.api.types.is_numeric_dtype(series):
            mean = series.mean()
            std = series.std(ddof=0)
            mn = series.min()
            median = series.median()
            mx = series.max()
            missing = series.isna().sum()
            stats = {
                "mean": mean,
                "sd": std,
                "min": mn,
                "median": median,
                "max": mx,
                "n_missing": missing,
            }
            for stat_name, val in stats.items():
                rows.append({
                    "column": col_name,
                    "statistic": stat_name,
                    "overall": np.nan,  # placeholder, will fill later
                    "class0": np.nan,
                    "class1": np.nan,
                })
                # We'll fill values after gathering all rows for simplicity
        else:
            # categorical
            n_levels = series.nunique(dropna=True)
            vc = series.value_counts(normalize=True, dropna=True)
            top_share = vc.iloc[0] if not vc.empty else 0.0
            stats = {
                "n_levels": n_levels,
                "top_level_share": top_share,
            }
            for stat_name, val in stats.items():
                rows.append({
                    "column": col_name,
                    "statistic": stat_name,
                    "overall": np.nan,
                    "class0": np.nan,
                    "class1": np.nan,
                })

    # Compute overall stats first to fill 'overall' column
    overall_rows = []
    for col in numeric_cols:
        s = df[col]
        mean = s.mean()
        std = s.std(ddof=0)
        mn = s.min()
        median = s.median()
        mx = s.max()
        missing = s.isna().sum()
        for stat_name, val in zip(
            ["mean", "sd", "min", "median", "max", "n_missing"],
            [mean, std, mn, median, mx, missing],
        ):
            overall_rows.append({
                "column": col,
                "statistic": stat_name,
                "overall": val,
                "class0": np.nan,
                "class1": np.nan,
            })
    for col in categorical_cols:
        s = df[col]
        n_levels = s.nunique(dropna=True)
        vc = s.value_counts(normalize=True, dropna=True)
        top_share = vc.iloc[0] if not vc.empty else 0.0
        for stat_name, val in zip(
            ["n_levels", "top_level_share"],
            [n_levels, top_share],
        ):
            overall_rows.append({
                "column": col,
                "statistic": stat_name,
                "overall": val,
                "class0": np.nan,
                "class1": np.nan,
            })

    # Compute per-class stats (target is binary)
    classes = df[target_col].dropna().unique()
    class_masks = {}
    for cls in classes:
        class_masks[cls] = df[target_col] == cls

    # We'll create rows for each class and later merge
    class_rows = {cls: [] for cls in classes}
    for col in numeric_cols:
        s = df[col]
        for cls, mask in class_masks.items():
            sub = s[mask]
            mean = sub.mean()
            std = sub.std(ddof=0)
            mn = sub.min()
            median = sub.median()
            mx = sub.max()
            missing = sub.isna().sum()
            for stat_name, val in zip(
                ["mean", "sd", "min", "median", "max", "n_missing"],
                [mean, std, mn, median, mx, missing],
            ):
                class_rows[cls].append({
                    "column": col,
                    "statistic": stat_name,
                    "overall": np.nan,
                    f"class{int(cls)}": val,
                })
    for col in categorical_cols:
        s = df[col]
        for cls, mask in class_masks.items():
            sub = s[mask]
            n_levels = sub.nunique(dropna=True)
            vc = sub.value_counts(normalize=True, dropna=True)
            top_share = vc.iloc[0] if not vc.empty else 0.0
            for stat_name, val in zip(
                ["n_levels", "top_level_share"],
                [n_levels, top_share],
            ):
                class_rows[cls].append({
                    "column": col,
                    "statistic": stat_name,
                    "overall": np.nan,
                    f"class{int(cls)}": val,
                })

    # Combine overall and per-class rows
    combined = []
    # For each overall row, fill class columns from class_rows
    for orow in overall_rows:
        col = orow["column"]
        stat = orow["statistic"]
        overall_val = orow["overall"]
        new_row = {"column": col, "statistic": stat, "overall": overall_val}
        for cls in classes:
            # Find matching class row
            match = None
            for crow in class_rows[cls]:
                if crow["column"] == col and crow["statistic"] == stat:
                    match = crow
                    break
            new_row[f"class{int(cls)}"] = match[f"class{int(cls)}"] if match else np.nan
        combined.append(new_row)

    # Create DataFrame
    summary_df = pd.DataFrame(combined)
    # Order columns: column, statistic, overall, class0, class1 (if present)
    class_cols = [f"class{int(c)}" for c in classes]
    summary_df = summary_df[["column", "statistic", "overall"] + class_cols]

    # Round numeric values to 4 significant digits (approx via 4 decimal places for simplicity)
    numeric_cols_df = summary_df.select_dtypes(include=[np.number]).columns
    summary_df[numeric_cols_df] = summary_df[numeric_cols_df].round(4)

    # Save output
    output_dir = mlca_runtime.output_dir()
    mlca_runtime.save_table(summary_df, "distributions.csv")

    # Record facts
    n_numeric = len(numeric_cols)
    n_categorical = len(categorical_cols)
    mlca_runtime.record_fact_candidate("n_numeric", n_numeric, source="distributions.csv")
    mlca_runtime.record_fact_candidate("n_categorical", n_categorical, source="distributions.csv")

    # Print limited diagnostics
    print(f"Rows: {df.shape[0]}, Cols: {df.shape[1]}")
    print(f"Numeric columns: {n_numeric}")
    print(f"Categorical columns: {n_categorical}")
    print(f"Target distribution: {df[target_col].value_counts().to_dict()}")
    print("EDA summary saved to distributions.csv")

if __name__ == "__main__":
    main()
