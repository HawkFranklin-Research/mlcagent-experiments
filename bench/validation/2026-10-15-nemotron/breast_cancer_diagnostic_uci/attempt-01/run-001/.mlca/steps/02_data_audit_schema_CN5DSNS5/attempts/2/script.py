import mlca_runtime
import pandas as pd

def main():
    mlca_runtime.set_seed(0)
    paths = mlca_runtime.inputs()
    df = pd.read_csv(paths["breast_cancer_diagnostic_uci"])
    _ = paths["_protocol"]  # load to respect declaration
    n_rows, n_cols = df.shape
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
    mlca_runtime.save_json(value=summary, name="schema.json", kind="table")
    missing_total = df.isnull().sum().sum()
    mlca_runtime.record_fact_candidate(key="n_rows", value=n_rows, source="schema.json")
    mlca_runtime.record_fact_candidate(key="n_columns", value=n_cols, source="schema.json")
    mlca_runtime.record_fact_candidate(key="missing.total", value=missing_total, source="schema.json")
    print(f"Rows: {n_rows}, Columns: {n_cols}, Missing total: {missing_total}")

if __name__ == "__main__":
    main()
