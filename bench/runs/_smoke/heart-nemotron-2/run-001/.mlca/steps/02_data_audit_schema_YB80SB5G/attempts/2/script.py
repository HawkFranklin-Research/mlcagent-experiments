import pandas as pd
import mlca_runtime

def main():
    inputs = mlca_runtime.inputs()
    if not inputs:
        raise ValueError("No input files provided.")
    # Use the first input file (assumed to be a CSV)
    input_path = next(iter(inputs.values()))
    df = pd.read_csv(input_path)

    n_rows, n_columns = df.shape
    missing_total = df.isna().sum().sum()

    schema_rows = []
    for col in df.columns:
        series = df[col]
        n_unique = series.nunique()
        n_missing = series.isna().sum()
        pct_missing = (n_missing / n_rows * 100) if n_rows else 0.0
        schema_rows.append({
            "name": col,
            "dtype": str(series.dtype),
            "n_unique": n_unique,
            "n_missing": n_missing,
            "pct_missing": pct_missing
        })
    schema_df = pd.DataFrame(schema_rows)

    # Save the schema table as required output
    mlca_runtime.save_table(schema_df, name="schema.json", caption="Column schema")

    # Record facts derived from the schema
    mlca_runtime.record_fact_candidate(key="n_rows", value=n_rows, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate(key="n_columns", value=n_columns, unit=None, source="schema.json")
    mlca_runtime.record_fact_candidate(key="missing.total", value=missing_total, unit=None, source="schema.json")

if __name__ == "__main__":
    main()
