import mlca_runtime
import pandas as pd
import numpy as np
import json

def main():
    # Set seed for reproducibility
    mlca_runtime.set_seed(0)

    # Obtain input paths
    inputs = mlca_runtime.inputs()
    lung_path = inputs["lung_cancer_survival"]
    protocol_path = inputs["_protocol"]

    # Load data
    df = pd.read_csv(lung_path)
    _ = json.loads(protocol_path.read_text())  # protocol loaded but not used further

    # Brief information as given in the prompt
    brief = {
        "answers": {
            "aim": "Predict the recorded outcome using the declared features",
            "duration": "time",
            "event_column": "status",
            "repeated_subjects": "no",
            "target": "time",
            "unit": "One subject"
        },
        "columns": {
            "duration": "time",
            "event_column": "status",
            "target": "time"
        },
        "primary_data": "lung_cancer_survival",
        "task": {
            "type": "survival",
            "n_classes": None,
            "primary_metric": "c_index"
        },
        "excluded_columns": []
    }

    duration_col = brief["columns"]["duration"]
    event_col = brief["columns"]["event_column"]

    # Identify classes for grouping (based on event column)
    classes = df[event_col].dropna().unique()

    rows = []
    for col in df.columns:
        is_numeric = pd.api.types.is_numeric_dtype(df[col])
        for cls in classes:
            subset = df[df[event_col] == cls][col]
            if is_numeric:
                mean = subset.mean()
                sd = subset.std(ddof=0)
                min_val = subset.min()
                median = subset.median()
                max_val = subset.max()
                n_missing = subset.isna().sum()
                n_levels = np.nan
                top_share = np.nan
            else:
                # treat as categorical
                n_levels = subset.nunique()
                vc = subset.value_counts(normalize=True)
                top_share = vc.iloc[0] if len(vc) > 0 else np.nan
                mean = sd = min_val = median = max_val = np.nan
                n_missing = subset.isna().sum()
            rows.append({
                "column": col,
                "class": cls,
                "mean": mean,
                "sd": sd,
                "min": min_val,
                "median": median,
                "max": max_val,
                "n_missing": n_missing,
                "n_levels": n_levels,
                "top_level_share": top_share
            })

    summary_df = pd.DataFrame(rows)

    # Round floating point columns to 4 significant digits (approx via 4 decimal places)
    float_cols = ["mean", "sd", "min", "median", "max", "top_level_share"]
    for c in float_cols:
        if c in summary_df.columns:
            summary_df[c] = summary_df[c].round(4)

    # Save the summary table
    mlca_runtime.save_table(summary_df, "distributions.csv")

    # Count numeric and categorical columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns
    n_numeric = len(numeric_cols)
    n_categorical = len(categorical_cols)

    # Record facts
    mlca_runtime.record_fact_candidate("n_numeric", n_numeric, source="distributions.csv")
    mlca_runtime.record_fact_candidate("n_categorical", n_categorical, source="distributions.csv")

    # Brief console output (max 5 lines)
    print(f"Dataset shape: {df.shape}")
    print(f"Numeric columns: {n_numeric}")
    print(f"Categorical columns: {n_categorical}")
    print(f"Classes in {event_col}: {list(classes)}")
    print("Saved distributions.csv")

if __name__ == "__main__":
    main()
