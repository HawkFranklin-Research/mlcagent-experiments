import mlca_runtime
import pandas as pd
import json

def main():
    # Set seed for reproducibility (no randomness used here)
    mlca_runtime.set_seed(0)

    # Obtain input paths
    inputs = mlca_runtime.inputs()
    csv_path = inputs["heart_disease_cleveland_uci"]
    proto_path = inputs["_protocol"]

    # Load the dataset
    df = pd.read_csv(csv_path)

    # Load the protocol (required to be read, though not used for this action)
    with open(proto_path, "r") as f:
        protocol = json.load(f)

    # Compute per-column statistics
    n_rows = len(df)
    rows = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        n_unique = df[col].nunique(dropna=True)
        n_missing = df[col].isna().sum()
        pct_missing = (n_missing / n_rows) * 100 if n_rows > 0 else 0.0
        rows.append({
            "name": col,
            "dtype": dtype,
            "n_unique": int(n_unique),
            "n_missing": int(n_missing),
            "pct_missing": round(pct_missing, 4)
        })
    schema_df = pd.DataFrame(rows, columns=["name", "dtype", "n_unique", "n_missing", "pct_missing"])

    # Save the schema table as schema.json
    mlca_runtime.save_table(schema_df, name="schema.json")

    # Record required facts sourced from schema.json
    total_missing = int(df.isna().sum().sum())
    mlca_runtime.record_fact_candidate("n_rows", n_rows, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate("n_columns", len(df.columns), unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate("missing.total", total_missing, unit=None, source="schema.json")

    # Brief diagnostic output (max 5 lines)
    print(f"Dataset shape: {df.shape}")
    print(f"Total missing values: {total_missing}")

if __name__ == "__main__":
    main()
