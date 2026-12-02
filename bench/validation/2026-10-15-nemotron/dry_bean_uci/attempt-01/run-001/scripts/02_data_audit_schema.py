import mlca_runtime
import pandas as pd
import json

def main():
    mlca_runtime.set_seed(0)
    inputs = mlca_runtime.inputs()
    df = pd.read_csv(inputs["dry_bean_uci"])
    with open(inputs["_protocol"]) as f:
        protocol = json.load(f)
    n_rows, n_cols = df.shape
    missing_total = int(df.isnull().sum().sum())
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
    mlca_runtime.save_table(summary_df, "schema.json")
    mlca_runtime.record_fact_candidate(key="n_rows", value=n_rows, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate(key="n_columns", value=n_cols, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate(key="missing.total", value=missing_total, unit=None, source="schema.json")
    print(f"Rows: {n_rows}, Columns: {n_cols}")

if __name__ == "__main__":
    main()
