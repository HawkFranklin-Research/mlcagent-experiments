import mlca_runtime
import pandas as pd
import json

def main():
    mlca_runtime.set_seed(0)
    paths = mlca_runtime.inputs()
    # read protocol to respect declaration
    with open(paths["_protocol"], "r") as f:
        protocol = json.load(f)
    # load data
    df = pd.read_csv(paths["breast_cancer_diagnostic_uci"])
    n_rows, n_cols = df.shape
    # build column-wise summary
    summary = []
    for col in df.columns:
        series = df[col]
        summary.append({
            "name": col,
            "dtype": str(series.dtype),
            "n_unique": int(series.nunique()),
            "n_missing": int(series.isnull().sum()),
            "pct_missing": round((series.isnull().sum() / n_rows) * 100, 4) if n_rows else 0.0
        })
    # save schema.json as a table
    mlca_runtime.save_json(summary, "schema.json", "table")
    # compute missing total
    missing_total = df.isnull().sum().sum()
    # record required facts
    mlca_runtime.record_fact_candidate("n_rows", n_rows, None, "schema.json")
    mlca_runtime.record_fact_candidate("n_columns", n_cols, None, "schema.json")
    mlca_runtime.record_fact_candidate("missing.total", missing_total, None, "schema.json")
    # brief diagnostics
    print(f"Rows: {n_rows}, Columns: {n_cols}, Missing total: {missing_total}")

if __name__ == "__main__":
    main()
