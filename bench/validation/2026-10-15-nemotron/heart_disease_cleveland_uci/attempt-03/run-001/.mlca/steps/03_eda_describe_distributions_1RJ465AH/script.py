import mlca_runtime
import pandas as pd
import json
import numpy as np

def _round_sig(x, sig=4):
    if x == 0 or not np.isfinite(x):
        return x
    return np.round(x, sig - int(np.floor(np.log10(np.abs(x)))) - 1)

def main():
    mlca_runtime.set_seed(0)
    inputs = mlca_runtime.inputs()
    data_path = inputs["heart_disease_cleveland_uci"]
    proto_path = inputs["_protocol"]
    
    df = pd.read_csv(data_path)
    _ = json.loads(proto_path.read_text())  # protocol not needed further
    
    target = "heart_disease_binary"
    if target not in df.columns:
        raise ValueError(f"Target column {target} not found in data")
    
    feature_cols = [c for c in df.columns if c != target]
    
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
    
    n_numeric = len(numeric_cols)
    n_categorical = len(categorical_cols)
    
    rows = []
    classes = df[target].dropna().unique()
    
    for cls in classes:
        sub = df[df[target] == cls]
        n_sub = len(sub)
        for col in numeric_cols:
            vals = sub[col]
            rows.append({
                "variable": col,
                "class": cls,
                "metric": "mean",
                "value": _round_sig(vals.mean())
            })
            rows.append({
                "variable": col,
                "class": cls,
                "metric": "sd",
                "value": _round_sig(vals.std(ddof=0))
            })
            rows.append({
                "variable": col,
                "class": cls,
                "metric": "min",
                "value": _round_sig(vals.min())
            })
            rows.append({
                "variable": col,
                "class": cls,
                "metric": "median",
                "value": _round_sig(vals.median())
            })
            rows.append({
                "variable": col,
                "class": cls,
                "metric": "max",
                "value": _round_sig(vals.max())
            })
            rows.append({
                "variable": col,
                "class": cls,
                "metric": "n_missing",
                "value": int(vals.isna().sum())
            })
        for col in categorical_cols:
            vals = sub[col].dropna()
            n_levels = vals.nunique()
            top_share = (vals.value_counts().iloc[0] / len(vals)) if len(vals) > 0 else 0.0
            rows.append({
                "variable": col,
                "class": cls,
                "metric": "n_levels",
                "value": int(n_levels)
            })
            rows.append({
                "variable": col,
                "class": cls,
                "metric": "top_level_share",
                "value": _round_sig(top_share)
            })
    
    summary_df = pd.DataFrame(rows, columns=["variable", "class", "metric", "value"])
    
    out_dir = mlca_runtime.output_dir()
    out_path = out_dir / "distributions.csv"
    summary_df.to_csv(out_path, index=False)
    mlca_runtime.save_table(summary_df, "distributions.csv")
    
    mlca_runtime.record_fact_candidate("n_numeric", n_numeric, source="distributions.csv")
    mlca_runtime.record_fact_candidate("n_categorical", n_categorical, source="distributions.csv")
    
    print(f"Features: {len(feature_cols)} (numeric={n_numeric}, categorical={n_categorical})")

if __name__ == "__main__":
    main()
