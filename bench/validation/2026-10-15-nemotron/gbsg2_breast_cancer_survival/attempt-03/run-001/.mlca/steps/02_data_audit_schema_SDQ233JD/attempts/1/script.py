import mlca_runtime
import pandas as pd
import json

def main():
    # Retrieve input paths
    inputs = mlca_runtime.inputs()
    data_path = inputs["gbsg2_breast_cancer_survival"]
    protocol_path = inputs["_protocol"]
    
    # Load data
    df = pd.read_csv(data_path)
    
    # Load protocol metadata (as required)
    protocol_json = json.loads(protocol_path.read_text())
    _ = protocol_json.get("task")
    _ = protocol_json.get("primary_metric")
    _ = protocol_json.get("outcome_columns", [])
    _ = protocol_json.get("excluded_columns", [])
    
    # Build column summary table
    rows = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        n_unique = df[col].nunique(dropna=True)
        n_missing = df[col].isna().sum()
        pct_missing = (n_missing / len(df)) * 100 if len(df) > 0 else 0.0
        rows.append({
            "name": col,
            "dtype": dtype,
            "n_unique": int(n_unique),
            "n_missing": int(n_missing),
            "pct_missing": round(pct_missing, 4)
        })
    schema_df = pd.DataFrame(rows)
    
    # Save the schema table
    mlca_runtime.save_table(schema_df, "schema.json")
    
    # Record required facts
    n_rows = len(df)
    n_columns = len(df.columns)
    missing_total = df.isna().sum().sum()
    mlca_runtime.record_fact_candidate("n_rows", n_rows, source="schema.json")
    mlca_runtime.record_fact_candidate("n_columns", n_columns, source="schema.json")
    mlca_runtime.record_fact_candidate("missing.total", missing_total, source="schema.json")
    
    # Minimal console output
    print(f"Rows: {n_rows}, Columns: {n_columns}, Total missing: {missing_total}")

if __name__ == "__main__":
    main()
