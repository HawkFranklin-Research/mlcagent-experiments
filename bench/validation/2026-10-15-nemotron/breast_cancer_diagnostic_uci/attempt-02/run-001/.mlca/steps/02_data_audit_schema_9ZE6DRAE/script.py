import mlca_runtime
import pandas as pd
import json

def main():
    # Obtain input paths
    inputs = mlca_runtime.inputs()
    data_path = inputs["breast_cancer_diagnostic_uci"]
    protocol_path = inputs["_protocol"]

    # Read the CSV data
    df = pd.read_csv(data_path)

    # Optionally read the protocol (not used further but required by spec)
    _ = json.loads(protocol_path.read_text())

    # Build column-wise summary
    rows = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        n_unique = df[col].nunique()
        n_missing = df[col].isna().sum()
        pct_missing = (n_missing / len(df)) * 100 if len(df) > 0 else 0.0
        rows.append({
            "name": col,
            "dtype": dtype,
            "n_unique": int(n_unique),
            "n_missing": int(n_missing),
            "pct_missing": round(pct_missing, 4)
        })
    summary_df = pd.DataFrame(rows)

    # Save the summary as schema.json (JSON representation of a table)
    mlca_runtime.save_json(summary_df.to_dict(orient="records"), "schema.json")

    # Compute and record required facts
    n_rows = df.shape[0]
    n_columns = df.shape[1]
    missing_total = df.isna().sum().sum()
    mlca_runtime.record_fact_candidate("n_rows", n_rows, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate("n_columns", n_columns, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate("missing.total", missing_total, unit=None, source="schema.json")

    # Brief console output (limited to a few short lines)
    print(f"Processed {n_rows} rows, {n_columns} columns, total missing: {missing_total}")

if __name__ == "__main__":
    main()
