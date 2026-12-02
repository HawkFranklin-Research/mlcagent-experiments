import mlca_runtime
import pandas as pd
import json

def main():
    # Get input paths
    paths = mlca_runtime.inputs()
    data_path = paths["lung_cancer_survival"]
    proto_path = paths["_protocol"]
    
    # Load data and protocol
    df = pd.read_csv(data_path)
    with open(proto_path, "r") as f:
        proto = json.load(f)
    
    # Columns to exclude (if any)
    excluded = set(proto.get("excluded_columns", []))
    cols = [c for c in df.columns if c not in excluded]
    
    # Build column-wise summary
    summary_rows = []
    for col in cols:
        s = df[col]
        n_unique = s.nunique()
        n_missing = s.isna().sum()
        pct_missing = (n_missing / len(df)) * 100 if len(df) > 0 else 0.0
        summary_rows.append({
            "name": col,
            "dtype": str(s.dtype),
            "n_unique": int(n_unique),
            "n_missing": int(n_missing),
            "pct_missing": float(pct_missing)
        })
    
    schema_df = pd.DataFrame(
        summary_rows,
        columns=["name", "dtype", "n_unique", "n_missing", "pct_missing"]
    )
    # Keep integers as ints, round percentage to 4 significant digits
    schema_df["pct_missing"] = schema_df["pct_missing"].round(4)
    
    # Save the summary table
    mlca_runtime.save_table(schema_df, "schema.json", caption="Column-wise summary")
    
    # Compute and record required facts
    n_rows = len(df)
    n_columns = len(schema_df)
    missing_total = int(schema_df["n_missing"].sum())
    
    mlca_runtime.record_fact_candidate("n_rows", n_rows, source="schema.json")
    mlca_runtime.record_fact_candidate("n_columns", n_columns, source="schema.json")
    mlca_runtime.record_fact_candidate("missing.total", missing_total, source="schema.json")
    
    # Brief diagnostics (max 5 short lines)
    print(f"Rows: {n_rows}, Columns summarized: {n_columns}")
    print(f"Total missing values: {missing_total}")

if __name__ == "__main__":
    main()
