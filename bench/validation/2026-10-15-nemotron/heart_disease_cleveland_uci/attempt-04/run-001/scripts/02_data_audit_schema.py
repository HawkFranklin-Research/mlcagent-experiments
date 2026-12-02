import mlca_runtime
import pandas as pd
import json

def main():
    inputs = mlca_runtime.inputs()
    csv_path = inputs["heart_disease_cleveland_uci"]
    protocol_path = inputs["_protocol"]

    # Load data
    df = pd.read_csv(csv_path)
    # Load protocol (not strictly needed for schema, but read as required)
    _ = json.loads(protocol_path.read_text())

    # Build schema table
    rows = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        n_unique = df[col].nunique()
        n_missing = df[col].isna().sum()
        pct_missing = (n_missing / len(df)) * 100 if len(df) > 0 else 0.0
        rows.append({
            "name": col,
            "dtype": dtype,
            "n_unique": n_unique,
            "n_missing": int(n_missing),
            "pct_missing": round(pct_missing, 4)
        })
    schema_df = pd.DataFrame(rows, columns=["name", "dtype", "n_unique", "n_missing", "pct_missing"])

    # Save schema.json
    mlca_runtime.save_table(schema_df, "schema.json")

    # Record facts
    n_rows = len(df)
    n_columns = len(df.columns)
    missing_total = df.isna().sum().sum()

    mlca_runtime.record_fact_candidate(key="n_rows", value=n_rows, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate(key="n_columns", value=n_columns, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate(key="missing.total", value=missing_total, unit=None, source="schema.json")

    # Brief output
    print(f"Rows: {n_rows}, Cols: {n_columns}, Missing total: {missing_total}")

if __name__ == "__main__":
    main()
