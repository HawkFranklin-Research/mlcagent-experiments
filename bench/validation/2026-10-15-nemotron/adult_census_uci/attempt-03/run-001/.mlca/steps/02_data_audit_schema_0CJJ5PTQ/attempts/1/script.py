import mlca_runtime
import pandas as pd
import json
import numpy as np

def round_sig(x, sig=4):
    if x == 0:
        return 0
    return round(x, sig - int(np.floor(np.log10(abs(x)))) - 1)

def main():
    # Set seed for reproducibility
    mlca_runtime.set_seed(0)
    
    # Retrieve input paths
    inputs = mlca_runtime.inputs()
    csv_path = inputs["adult_census_uci"]
    json_path = inputs["_protocol"]
    
    # Load data and protocol
    df = pd.read_csv(csv_path)
    protocol = json.loads(json_path.read_text())
    excluded = protocol.get("excluded_columns", [])
    
    # Determine columns to include (exclude those listed in protocol)
    cols = [c for c in df.columns if c not in excluded]
    
    # Build schema table: one row per column
    records = []
    for col in cols:
        series = df[col]
        name = col
        dtype = str(series.dtype)
        n_unique = series.nunique()
        n_missing = series.isna().sum()
        pct_missing = (n_missing / len(df)) * 100.0
        
        records.append({
            "name": name,
            "dtype": dtype,
            "n_unique": n_unique,
            "n_missing": n_missing,
            "pct_missing": pct_missing
        })
    
    schema_df = pd.DataFrame.from_records(records)
    
    # Round numeric columns to 4 significant digits
    for col in ["n_unique", "n_missing", "pct_missing"]:
        if col in schema_df.columns:
            schema_df[col] = schema_df[col].apply(
                lambda x: round_sig(x, 4) if isinstance(x, (int, float)) else x
            )
    
    # Save the schema table as required output
    mlca_runtime.save_table(schema_df, "schema.json")
    
    # Compute facts to record
    n_rows = len(df)
    n_columns = len(df.columns)  # total columns in the original dataset
    missing_total = df.isna().sum().sum()
    
    # Record facts with source schema.json
    mlca_runtime.record_fact_candidate("n_rows", n_rows, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate("n_columns", n_columns, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate("missing.total", missing_total, unit=None, source="schema.json")
    
    # Brief console output (max 5 lines)
    print(f"Rows: {n_rows}")
    print(f"Columns: {n_columns}")
    print(f"Missing total: {missing_total}")

if __name__ == "__main__":
    main()
