import mlca_runtime
import pandas as pd
import json

def main():
    inputs = mlca_runtime.inputs()
    dry_path = inputs["dry_bean_uci"]
    proto_path = inputs["_protocol"]
    
    # Load the dataset
    df = pd.read_csv(dry_path)
    
    # Load the protocol (required by instruction, though not used further)
    _ = json.loads(proto_path.read_text())
    
    # Create per‑column summary
    summary_rows = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        n_unique = df[col].nunique(dropna=True)
        n_missing = df[col].isna().sum()
        pct_missing = (n_missing / len(df)) * 100.0
        summary_rows.append({
            "name": col,
            "dtype": dtype,
            "n_unique": int(n_unique),
            "n_missing": int(n_missing),
            "pct_missing": round(pct_missing, 4)
        })
    summary_df = pd.DataFrame(summary_rows,
                              columns=["name", "dtype", "n_unique", "n_missing", "pct_missing"])
    
    # Save the schema table
    mlca_runtime.save_table(summary_df, "schema.json")
    
    # Record required facts
    n_rows = len(df)
    n_columns = len(df.columns)
    missing_total = df.isna().sum().sum()
    mlca_runtime.record_fact_candidate("n_rows", n_rows, source="schema.json")
    mlca_runtime.record_fact_candidate("n_columns", n_columns, source="schema.json")
    mlca_runtime.record_fact_candidate("missing.total", missing_total, source="schema.json")

if __name__ == "__main__":
    main()
