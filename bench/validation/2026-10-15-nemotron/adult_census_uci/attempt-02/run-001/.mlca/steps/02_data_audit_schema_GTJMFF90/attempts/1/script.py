import mlca_runtime
import pandas as pd
import json

def main():
    # Obtain input paths
    inputs = mlca_runtime.inputs()
    adult_path = inputs['adult_census_uci']
    protocol_path = inputs['_protocol']

    # Load data
    df = pd.read_csv(adult_path)

    # Load protocol (not strictly needed for summary, but read as declared)
    with open(protocol_path, 'r') as f:
        protocol = json.load(f)

    # Compute column-wise summary
    n_rows = len(df)
    n_cols = len(df.columns)
    total_missing = 0
    rows = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        n_unique = df[col].nunique(dropna=False)
        n_missing = df[col].isna().sum()
        pct_missing = (n_missing / n_rows) * 100 if n_rows > 0 else 0.0
        total_missing += n_missing
        rows.append({
            'name': col,
            'dtype': dtype,
            'n_unique': int(n_unique),
            'n_missing': int(n_missing),
            'pct_missing': round(pct_missing, 4)
        })

    summary_df = pd.DataFrame(rows)

    # Save summary as JSON file schema.json
    records = summary_df.to_dict(orient='records')
    mlca_runtime.save_json(records, "schema.json")

    # Record required facts
    mlca_runtime.record_fact_candidate(key="n_rows", value=n_rows, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate(key="n_columns", value=n_cols, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate(key="missing.total", value=int(total_missing), unit=None, source="schema.json")

    # Brief console output (limited to a few lines)
    print(f"Dataset shape: {n_rows} rows × {n_cols} columns")
    print(f"Total missing values: {total_missing}")

if __name__ == "__main__":
    main()
