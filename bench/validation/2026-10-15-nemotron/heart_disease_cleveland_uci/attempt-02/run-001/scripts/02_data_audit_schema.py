import mlca_runtime
import pandas as pd
import json

def main():
    # Obtain input paths
    inputs = mlca_runtime.inputs()
    csv_path = inputs["heart_disease_cleveland_uci"]
    protocol_path = inputs["_protocol"]
    
    # Load data
    df = pd.read_csv(csv_path)
    
    # Load protocol (as declared, though not needed for this summary)
    with open(protocol_path, "r") as f:
        protocol = json.load(f)
    
    # Build column summary table
    rows = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        n_unique = df[col].nunique()
        n_missing = df[col].isna().sum()
        pct_missing = (n_missing / len(df)) * 100.0 if len(df) > 0 else 0.0
        rows.append({
            "name": col,
            "dtype": dtype,
            "n_unique": n_unique,
            "n_missing": int(n_missing),
            "pct_missing": round(pct_missing, 4)
        })
    summary_df = pd.DataFrame(rows, columns=["name", "dtype", "n_unique", "n_missing", "pct_missing"])
    
    # Save the summary as schema.json (table)
    mlca_runtime.save_table(summary_df, "schema.json")
    
    # Record required facts
    n_rows = len(df)
    n_columns = len(df.columns)
    missing_total = int(df.isna().sum().sum())
    mlca_runtime.record_fact_candidate("n_rows", n_rows, source="schema.json")
    mlca_runtime.record_fact_candidate("n_columns", n_columns, source="schema.json")
    mlca_runtime.record_fact_candidate("missing.total", missing_total, source="schema.json")
    
    # Brief diagnostic output (≤5 lines)
    print(f"Rows: {n_rows}, Columns: {n_columns}, Missing total: {missing_total}")

if __name__ == "__main__":
    main()
