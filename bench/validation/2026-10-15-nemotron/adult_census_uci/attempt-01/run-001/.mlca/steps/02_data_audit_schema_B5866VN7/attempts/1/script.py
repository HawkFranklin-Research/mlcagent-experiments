import mlca_runtime
import pandas as pd
import json

def main():
    # Obtain input paths
    inputs = mlca_runtime.inputs()
    csv_path = inputs["adult_census_uci"]
    json_path = inputs["_protocol"]

    # Load data and protocol
    df = pd.read_csv(csv_path)
    with open(json_path, 'r') as f:
        protocol = json.load(f)  # protocol not used further but read as declared

    # Build schema table: one row per column
    rows = []
    n_rows = len(df)
    for col in df.columns:
        dtype = str(df[col].dtype)
        n_unique = df[col].nunique(dropna=True)
        n_missing = int(df[col].isna().sum())
        pct_missing = (n_missing / n_rows * 100) if n_rows > 0 else 0.0
        # Round to 4 significant digits
        pct_missing_4sig = float(f"{pct_missing:.4g}")
        rows.append({
            "name": col,
            "dtype": dtype,
            "n_unique": n_unique,
            "n_missing": n_missing,
            "pct_missing": pct_missing_4sig
        })
    schema_df = pd.DataFrame(rows, columns=["name", "dtype", "n_unique", "n_missing", "pct_missing"])

    # Save schema.json as a table
    mlca_runtime.save_table(schema_df, name="schema.json")

    # Record required facts from the schema
    n_columns = len(df.columns)
    missing_total = int(df.isna().sum().sum())
    mlca_runtime.record_fact_candidate("n_rows", n_rows, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate("n_columns", n_columns, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate("missing.total", missing_total, unit=None, source="schema.json")

    # Brief console output (one line)
    print(f"Rows: {n_rows}, Columns: {n_columns}, Missing total: {missing_total}")

if __name__ == "__main__":
    main()
