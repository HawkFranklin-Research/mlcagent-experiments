import mlca_runtime
import pandas as pd
import json

def main():
    inputs = mlca_runtime.inputs()
    csv_path = inputs["breast_cancer_diagnostic_uci"]
    protocol_path = inputs["_protocol"]
    
    # Load data
    df = pd.read_csv(csv_path)
    # Load protocol (not required for stats, but read as per spec)
    _ = json.loads(protocol_path.read_text())
    
    # Build column summary
    rows = []
    for col in df.columns:
        s = df[col]
        rows.append({
            "name": col,
            "dtype": str(s.dtype),
            "n_unique": s.nunique(dropna=True),
            "n_missing": int(s.isna().sum()),
            "pct_missing": (s.isna().sum() / len(s) * 100.0) if len(s) > 0 else 0.0
        })
    summary = pd.DataFrame(rows, columns=["name", "dtype", "n_unique", "n_missing", "pct_missing"])
    
    # Save schema.json
    mlca_runtime.save_table(summary, name="schema.json")
    
    # Record facts
    n_rows = len(df)
    n_columns = len(df.columns)
    missing_total = int(df.isna().sum().sum())
    mlca_runtime.record_fact_candidate("n_rows", n_rows, source="schema.json")
    mlca_runtime.record_fact_candidate("n_columns", n_columns, source="schema.json")
    mlca_runtime.record_fact_candidate("missing.total", missing_total, source="schema.json")
    
    # Brief output
    print(f"Rows: {n_rows}, Columns: {n_columns}, Missing total: {missing_total}")

if __name__ == "__main__":
    main()
