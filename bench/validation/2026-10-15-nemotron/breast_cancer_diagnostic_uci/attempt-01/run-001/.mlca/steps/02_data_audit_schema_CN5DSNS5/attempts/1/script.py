import mlca_runtime
import pandas as pd

def main():
    # Set seed for reproducibility (optional)
    mlca_runtime.set_seed(0)

    # Obtain input paths
    paths = mlca_runtime.inputs()
    csv_path = paths["breast_cancer_diagnostic_uci"]
    _ = paths["_protocol"]  # protocol not needed for this action, but loaded to respect declaration

    # Load data
    df = pd.read_csv(csv_path)

    # Compute column-wise summary
    summary_rows = []
    n_rows, n_cols = df.shape
    for col in df.columns:
        col_series = df[col]
        dtype = str(col_series.dtype)
        n_unique = col_series.nunique()
        n_missing = col_series.isnull().sum()
        pct_missing = (n_missing / n_rows) * 100 if n_rows > 0 else 0.0
        summary_rows.append({
            "name": col,
            "dtype": dtype,
            "n_unique": int(n_unique),
            "n_missing": int(n_missing),
            "pct_missing": round(pct_missing, 4)
        })

    # Save summary as JSON table
    mlca_runtime.save_json(
        value=summary_rows,
        name="schema.json",
        kind="table"
    )

    # Record required facts
    missing_total = df.isnull().sum().sum()
    mlca_runtime.record_fact_candidate(key="n_rows", value=n_rows, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate(key="n_columns", value=n_cols, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate(key="missing.total", value=missing_total, unit=None, source="schema.json")

    # Brief diagnostic output (max 5 short lines)
    print(f"Rows: {n_rows}, Columns: {n_cols}, Missing total: {missing_total}")

if __name__ == "__main__":
    main()
