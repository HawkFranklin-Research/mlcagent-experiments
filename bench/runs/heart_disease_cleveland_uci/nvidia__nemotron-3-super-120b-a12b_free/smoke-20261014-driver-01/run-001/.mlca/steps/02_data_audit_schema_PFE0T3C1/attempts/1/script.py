import pandas as pd
import math
import mlca_runtime

def sig_round(x, sig=4):
    if x == 0:
        return 0
    return round(x, sig - int(math.floor(math.log10(abs(x)))) - 1)

def main():
    mlca_runtime.set_seed()
    inputs = mlca_runtime.inputs()
    df_path = inputs["heart_disease_cleveland_uci"]
    protocol_path = inputs["_protocol"]  # not used for this action

    df = pd.read_csv(df_path)

    summary = []
    for col in df.columns:
        n_missing = df[col].isna().sum()
        pct_missing = (n_missing / len(df)) * 100 if len(df) > 0 else 0.0
        summary.append({
            "name": col,
            "dtype": str(df[col].dtype),
            "n_unique": int(df[col].nunique()),
            "n_missing": int(n_missing),
            "pct_missing": float(sig_round(pct_missing))
        })

    # Save schema.json
    mlca_runtime.save_json("schema.json", summary)

    # Record facts
    n_rows = df.shape[0]
    n_cols = df.shape[1]
    missing_total = df.isna().sum().sum()
    mlca_runtime.record_fact_candidate("n_rows", n_rows, source="schema.json")
    mlca_runtime.record_fact_candidate("n_columns", n_cols, source="schema.json")
    mlca_runtime.record_fact_candidate("missing.total", missing_total, source="schema.json")

    # Brief diagnostic output (≤5 lines)
    print(f"Rows: {n_rows}, Cols: {n_cols}, Missing total: {missing_total}")

if __name__ == "__main__":
    main()
