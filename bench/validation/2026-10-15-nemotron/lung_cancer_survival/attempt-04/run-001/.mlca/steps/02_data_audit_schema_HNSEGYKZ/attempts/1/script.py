import mlca_runtime
import pandas as pd
import json

def main():
    mlca_runtime.set_seed(0)
    inputs = mlca_runtime.inputs()
    
    # Load data
    data_path = inputs["lung_cancer_survival"]
    df = pd.read_csv(data_path)
    
    # Load protocol (as required, though not used for schema)
    proto_path = inputs["_protocol"]
    _ = json.loads(proto_path.read_text())
    
    # Build column-wise summary
    rows = []
    for col in df.columns:
        series = df[col]
        dtype = str(series.dtype)
        n_unique = series.nunique(dropna=True)
        n_missing = series.isnull().sum()
        pct_missing = (n_missing / len(df)) * 100.0 if len(df) > 0 else 0.0
        rows.append({
            "name": col,
            "dtype": dtype,
            "n_unique": n_unique,
            "n_missing": int(n_missing),
            "pct_missing": round(pct_missing, 4)
        })
    schema_df = pd.DataFrame(rows)
    
    # Save schema.json
    saved_path = mlca_runtime.save_table(schema_df, name="schema.json", caption="Column-wise summary")
    
    # Record facts from the schema
    n_rows = df.shape[0]
    n_cols = df.shape[1]
    missing_total = int(df.isnull().sum().sum())
    mlca_runtime.record_fact_candidate("n_rows", n_rows, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate("n_columns", n_cols, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate("missing.total", missing_total, unit=None, source="schema.json")
    
    # Limited console output
    print(f"Loaded data shape: {df.shape}")
    print(f"Schema saved to {saved_path.name}")
    print(f"Missing total: {missing_total}")

if __name__ == "__main__":
    main()
