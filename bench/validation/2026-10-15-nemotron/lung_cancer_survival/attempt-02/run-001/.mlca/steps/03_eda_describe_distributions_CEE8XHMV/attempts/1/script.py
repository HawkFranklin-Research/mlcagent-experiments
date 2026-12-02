import mlca_runtime
import pandas as pd
import numpy as np
import json

def main():
    # Obtain input paths
    inputs = mlca_runtime.inputs()
    lung_path = inputs['lung_cancer_survival']
    protocol_path = inputs['_protocol']

    # Load data
    df = pd.read_csv(lung_path)
    with open(protocol_path, 'r') as f:
        protocol = json.load(f)

    # Extract relevant info from protocol
    task_info = protocol.get('task', {})
    task_type = task_info.get('type')
    cols_info = protocol.get('columns', {})
    event_col = cols_info.get('event_column')
    target_col = cols_info.get('target')
    duration_col = cols_info.get('duration')
    excluded = set(protocol.get('excluded_columns', []))

    # Determine columns to analyse
    all_cols = [c for c in df.columns if c not in excluded]

    # Identify numeric and categorical columns
    numeric_cols = df[all_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df[all_cols].select_dtypes(exclude=[np.number]).columns.tolist()
    n_numeric = len(numeric_cols)
    n_categorical = len(categorical_cols)

    # Determine grouping column (target class) if useful
    if task_type in ['binary', 'multiclass']:
        group_col = cols_info.get('target')
    elif task_type == 'survival':
        group_col = cols_info.get('event_col', event_col)
    else:
        group_col = None

    # Prepare summary records
    records = []

    def summarize(subdf, class_label):
        for col in all_cols:
            if col in numeric_cols:
                vals = subdf[col]
                mean = float(vals.mean())
                sd = float(vals.std(ddof=0))
                minv = float(vals.min())
                median = float(vals.median())
                maxv = float(vals.max())
                n_missing = int(vals.isna().sum())
                for stat_name, val in [('mean', mean), ('sd', sd), ('min', minv),
                                       ('median', median), ('max', maxv),
                                       ('n_missing', n_missing)]:
                    records.append({
                        'variable': col,
                        'class': class_label,
                        'stat': stat_name,
                        'value': round(val, 6)  # temporary, will round later
                    })
            else:  # categorical
                vals = subdf[col].dropna()
                n_levels = int(vals.nunique())
                top_share = float(vals.value_counts(normalize=True).iloc[0]) if len(vals) > 0 else np.nan
                records.append({
                    'variable': col,
                    'class': class_label,
                    'stat': 'n_levels',
                    'value': n_levels
                })
                records.append({
                    'variable': col,
                    'class': class_label,
                    'stat': 'top_level_share',
                    'value': round(top_share, 6) if not np.isnan(top_share) else np.nan
                })

    # Overall summary (no grouping)
    summarize(df, 'overall')

    # Per-class summaries if grouping column exists and is valid
    if group_col and group_col in df.columns:
        class_vals = df[group_col].dropna().unique()
        for cv in class_vals:
            subdf = df[df[group_col] == cv]
            summarize(subdf, str(cv))

    # Build summary DataFrame
    summary_df = pd.DataFrame(records)
    # Round numeric values to 4 significant digits (using 4 decimal places as proxy)
    summary_df['value'] = pd.to_numeric(summary_df['value'], errors='coerce')
    summary_df['value'] = summary_df['value'].round(4)

    # Save distributions.csv
    output_dir = mlca_runtime.output_dir()
    distributions_path = mlca_runtime.save_table(summary_df, "distributions.csv",
                                                 caption="Summary statistics of features")
    # Record facts
    mlca_runtime.record_fact_candidate("n_numeric", n_numeric, unit=None, source="distributions.csv")
    mlca_runtime.record_fact_candidate("n_categorical", n_categorical, unit=None, source="distributions.csv")

    # Brief console output (max 5 lines)
    print(f"Loaded data shape: {df.shape}")
    print(f"Numeric columns: {n_numeric}")
    print(f"Categorical columns: {n_categorical}")
    if group_col:
        print(f"Groups identified: {df[group_col].nunique()}")
    print(f"Saved summary to: {distributions_path.name}")

if __name__ == "__main__":
    # Set a seed for reproducibility (not strictly needed for EDA)
    mlca_runtime.set_seed(42)
    main()
