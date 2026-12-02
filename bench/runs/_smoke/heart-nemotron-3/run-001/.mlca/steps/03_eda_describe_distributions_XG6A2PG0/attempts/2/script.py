import mlca_runtime
import pandas as pd
import json

def main():
    mlca_runtime.set_seed(0)
    inputs = mlca_runtime.inputs()
    df_path = inputs["heart_disease_cleveland_uci"]
    proto_path = inputs["_protocol"]
    
    df = pd.read_csv(df_path)
    with open(proto_path, 'r') as f:
        proto = json.load(f)
    
    # target column from protocol
    target_col = None
    if "columns" in proto and isinstance(proto["columns"], dict) and "target" in proto["columns"]:
        target_col = proto["columns"]["target"]
    elif "answers" in proto and isinstance(proto["answers"], dict) and "target" in proto["answers"]:
        target_col = proto["answers"]["target"]
    else:
        target_col = "heart_disease_binary"
    
    excluded = set(proto.get("excluded_columns", []))
    features = [c for c in df.columns if c not in excluded]
    
    def is_numeric(series):
        return pd.api.types.is_numeric_dtype(series)
    
    numeric_cols = [c for c in features if is_numeric(df[c])]
    categorical_cols = [c for c in features if not is_numeric(df[c])]
    
    if target_col in df.columns:
        target_vals = df[target_col].dropna().unique()
        groups = ["overall"] + [str(v) for v in target_vals]
    else:
        groups = ["overall"]
    
    rows = []
    for col in features:
        series = df[col]
        num = is_numeric(series)
        for g in groups:
            if g == "overall":
                sub = df
            else:
                sub = df[df[target_col].astype(str) == g]
            
            if num:
                mean = sub[col].mean()
                sd = sub[col].std(ddof=0)
                mn = sub[col].min()
                median = sub[col].median()
                mx = sub[col].max()
                n_missing = sub[col].isna().sum()
                n_levels = pd.NA
                top_share = pd.NA
            else:
                mean = sd = mn = median = mx = pd.NA
                valid = sub[col].dropna()
                n_levels = valid.nunique()
                top_share = valid.value_counts(normalize=True).iloc[0] if len(valid) > 0 else pd.NA
                n_missing = sub[col].isna().sum()
            
            rows.append({
                "column": col,
                "target_class": g,
                "mean": mean,
                "sd": sd,
                "min": mn,
                "median": median,
                "max": mx,
                "n_missing": n_missing,
                "n_levels": n_levels,
                "top_level_share": top_share
            })
    
    summary = pd.DataFrame(rows)
    for col in ["mean","sd","min","median","max","n_missing","n_levels","top_level_share"]:
        if col in summary.columns:
            summary[col] = pd.to_numeric(summary[col], errors='coerce').round(4)
    
    mlca_runtime.save_table(summary, "distributions.csv")
    
    n_numeric = len(numeric_cols)
    n_categorical = len(categorical_cols)
    mlca_runtime.record_fact_candidate("n_numeric", n_numeric, source="distributions.csv")
    mlca_runtime.record_fact_candidate("n_categorical", n_categorical, source="distributions.csv")
    
    print(f"Features: {len(features)} (numeric:{n_numeric}, categorical:{n_categorical})")
    print(f"Summary rows: {len(summary)}")

if __name__ == "__main__":
    main()
