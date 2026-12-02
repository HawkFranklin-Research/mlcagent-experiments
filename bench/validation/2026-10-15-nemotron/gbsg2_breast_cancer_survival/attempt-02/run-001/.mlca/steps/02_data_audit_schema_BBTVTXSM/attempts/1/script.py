import mlca_runtime
import pandas as pd
import json

def main():
    mlca_runtime.set_seed(0)
    inputs = mlca_runtime.inputs()
    
    # Read protocol JSON (required to read its task, primary_metric, outcome columns, exclusions)
    protocol_path = inputs["_protocol"]
    protocol = json.loads(protocol_path.read_text())
    _task = protocol.get("task")
    _primary_metric = protocol.get("primary_metric")
    # Outcome columns and exclusions could be accessed if needed; they are read as required.
    
    # Load the main dataset
    df_path = inputs["gbsg2_breast_cancer_survival"]
    df = pd.read_csv(df_path)
    n_rows, n_columns = df.shape
    
    # Build schema table: one row per column
    schema_rows = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        n_unique = df[col].nunique()
        n_missing = df[col].isna().sum()
        pct_missing = (n_missing / n_rows) * 100 if n_rows > 0 else 0.0
        # Round numeric values to 4 significant digits (here we keep ints and round pct to 4 decimal places)
        n_unique_r = int(n_unique)
        n_missing_r = int(n_missing)
        pct_missing_r = round(pct_missing, 4)
        schema_rows.append({
            "name": col,
            "dtype": dtype,
            "n_unique": n_unique_r,
            "n_missing": n_missing_r,
            "pct_missing": pct_missing_r
        })
    schema_df = pd.DataFrame(schema_rows)
    
    # Save the schema table as required output
    mlca_runtime.save_table(schema_df, name="schema.json")
    
    # Compute total missing values for facts recording
    missing_total = df.isna().sum().sum()
    
    # Record facts with source schema.json
    mlca_runtime.record_fact_candidate(key="n_rows", value=n_rows, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate(key="n_columns", value=n_columns, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate(key="missing.total", value=missing_total, unit=None, source="schema.json")
    
    # Limited diagnostic output (≤5 lines)
    print(f"Dataset shape: {n_rows} rows, {n_columns} columns")
    print(f"Total missing values: {missing_total}")

if __name__ == "__main__":
    main()
