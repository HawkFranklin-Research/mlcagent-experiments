import mlca_runtime
import pandas as pd
import json

def main():
    mlca_runtime.set_seed(0)
    inputs = mlca_runtime.inputs()
    # Load the dataset
    df = pd.read_csv(inputs["dry_bean_uci"])
    # Load the protocol (read as required, though not used for stats)
    with open(inputs["_protocol"]) as f:
        protocol = json.load(f)
    # Compute basic dataset dimensions
    n_rows, n_cols = df.shape
    missing_total = df.isnull().sum().sum()
    # Build per-column summary
    rows = []
    for col in df.columns:
        s = df[col]
        rows.append({
            "name": col,
            "dtype": str(s.dtype),
            "n_unique": s.nunique(dropna=True),
            "n_missing": int(s.isnull().sum()),
            "pct_missing": round((s.isnull().sum() / n_rows) * 100, 4) if n_rows else 0.0
        })
    summary_df = pd.DataFrame(rows, columns=["name", "dtype", "n_unique", "n_missing", "pct_missing"])
    # Save the schema table
    mlca_runtime.save_table(summary_df, "schema.json")
    # Record required facts
    mlca_runtime.record_fact_candidate("n_rows", n_rows, source="schema.json")
    mlca_runtime.record_fact_candidate("n_columns", n_cols, source="schema.json")
    mlca_runtime.record_fact_candidate("missing.total", missing_total, source="schema.json")
    # Brief console output
    print(f"Rows: {n_rows}, Columns: {n_cols}")

if __name__ == "__main__":
    main()
