import mlca_runtime
import pandas as pd
import json

def main():
    mlca_runtime.set_seed(42)
    inputs = mlca_runtime.inputs()
    
    # Load primary data
    data_path = inputs["lung_cancer_survival"]
    if data_path.suffix == ".csv":
        df = pd.read_csv(data_path)
    elif data_path.suffix == ".tsv":
        df = pd.read_csv(data_path, sep="\t")
    elif data_path.suffix in (".parquet", ".pq"):
        df = pd.read_parquet(data_path)
    else:
        df = pd.read_csv(data_path)  # fallback
    
    # Load protocol (not strictly needed for this action, but read as required)
    protocol_path = inputs["_protocol"]
    _ = json.loads(protocol_path.read_text())
    
    # Compute column-wise summary
    n_rows, n_cols = df.shape
    missing_total = df.isnull().sum().sum()
    
    rows = []
    for col in df.columns:
        col_series = df[col]
        dtype = str(col_series.dtype)
        n_unique = col_series.nunique(dropna=True)
        n_missing = col_series.isnull().sum()
        pct_missing = (n_missing / n_rows) * 100 if n_rows > 0 else 0.0
        rows.append({
            "name": col,
            "dtype": dtype,
            "n_unique": int(n_unique),
            "n_missing": int(n_missing),
            "pct_missing": round(pct_missing, 4)
        })
    
    summary_df = pd.DataFrame(rows, columns=["name", "dtype", "n_unique", "n_missing", "pct_missing"])
    
    # Save schema.json
    mlca_runtime.save_table(summary_df, name="schema.json", caption="Column summary")
    
    # Record required facts
    mlca_runtime.record_fact_candidate(key="n_rows", value=n_rows, source="schema.json")
    mlca_runtime.record_fact_candidate(key="n_columns", value=n_cols, source="schema.json")
    mlca_runtime.record_fact_candidate(key="missing.total", value=missing_total, source="schema.json")
    
    # Brief console output (max 5 lines)
    print(f"Rows: {n_rows}, Columns: {n_cols}, Total missing: {missing_total}")

if __name__ == "__main__":
    main()
