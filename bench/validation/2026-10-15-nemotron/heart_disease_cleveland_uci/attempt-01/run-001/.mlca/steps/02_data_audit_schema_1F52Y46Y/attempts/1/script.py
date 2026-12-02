import mlca_runtime
import pandas as pd
import json

def main():
    # Obtain input paths
    inputs = mlca_runtime.inputs()
    csv_path = inputs["heart_disease_cleveland_uci"]
    proto_path = inputs["_protocol"]

    # Load data and protocol
    df = pd.read_csv(csv_path)
    with open(proto_path, "r") as f:
        proto = json.load(f)

    # Determine columns to process (respect exclusions)
    excluded = proto.get("excluded_columns", [])
    cols = [c for c in df.columns if c not in excluded]

    # Build column-wise summary
    rows = []
    for col in cols:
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

    schema_df = pd.DataFrame(rows, columns=["name", "dtype", "n_unique", "n_missing", "pct_missing"])

    # Save the schema table
    mlca_runtime.save_table(schema_df, name="schema.json", caption="Columnwise schema")

    # Record required facts
    n_rows = len(df)
    n_columns = len(schema_df)
    missing_total = int(schema_df["n_missing"].sum())

    mlca_runtime.record_fact_candidate(key="n_rows", value=n_rows, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate(key="n_columns", value=n_columns, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate(key="missing.total", value=missing_total, unit=None, source="schema.json")

    # Brief diagnostic output (max 5 lines)
    print(f"Rows: {n_rows}, Columns considered: {n_columns}")
    print(f"Total missing values: {missing_total}")

if __name__ == "__main__":
    main()
