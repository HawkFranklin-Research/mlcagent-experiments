import mlca_runtime
import pandas as pd
import pickle
import json
from lifelines import CoxPHFitter

def main():
    mlca_runtime.set_seed(42)
    inputs = mlca_runtime.inputs()
    
    # Load data
    train_df = pd.read_parquet(inputs["train"])
    val_df = pd.read_parquet(inputs["val"])
    
    # Load preprocessor
    with open(inputs["05_preprocess_fit_preprocessing_G531C5H0/preprocessor.pkl"], "rb") as f:
        preprocessor = pickle.load(f)
    
    # Get feature names after preprocessing
    try:
        feature_names = preprocessor.get_feature_names_out()
    except AttributeError:
        with open(inputs["05_preprocess_fit_preprocessing_G531C5H0/manifest.json"]) as f:
            manifest = json.load(f)
        feature_names = manifest.get("features", [])
        if not feature_names:
            feature_names = [c for c in train_df.columns if c not in ["time", "status"]]
    
    # Transform
    X_train = pd.DataFrame(
        preprocessor.transform(train_df),
        index=train_df.index,
        columns=feature_names
    )
    X_val = pd.DataFrame(
        preprocessor.transform(val_df),
        index=val_df.index,
        columns=feature_names
    )
    
    # Outcome columns from protocol
    with open(inputs["_protocol"]) as f:
        protocol = json.load(f)
    cols = protocol.get("columns", {})
    duration_col = cols.get("duration", "time")
    event_col = cols.get("event_column", "status")
    
    # Prepare training dataframe for Cox
    train_cox = X_train.copy()
    train_cox[duration_col] = train_df[duration_col].values
    train_cox[event_col] = train_df[event_col].values
    
    # Univariate Cox p-values
    pvals = []
    for col in feature_names:
        try:
            cph = CoxPHFitter(penalizer=0.0)
            fitted = mlca_runtime.fit_record(
                cph,
                X=train_cox[[col, duration_col, event_col]],
                partition="train",
                duration_col=duration_col,
                event_col=event_col
            )
            p = fitted.summary.loc[col, "p"]
        except Exception:
            p = 1.0
        pvals.append((col, p))
    
    # Select features with p < 0.10, keep at most 20 (lowest p-values)
    pvals_sorted = sorted(pvals, key=lambda x: x[1])
    selected = [col for col, p in pvals_sorted if p < 0.10][:20]
    
    # Fit multivariate Cox on selected features (using fit_record)
    if selected:
        train_multi = train_cox[selected + [duration_col, event_col]]
        cph_multi = CoxPHFitter(penalizer=0.0)
        mlca_runtime.fit_record(
            cph_multi,
            X=train_multi,
            partition="train",
            duration_col=duration_col,
            event_col=event_col
        )
    
    # Save selector (list of selected feature names)
    mlca_runtime.save_model(selected, "selector.pkl")
    
    # Brief diagnostics (≤5 lines)
    print(f"Train rows: {train_df.shape[0]}")
    print(f"Preprocessed features: {X_train.shape[1]}")
    print(f"Selected features: {len(selected)}")
    if selected:
        print(f"Top selected: {selected[0]}")
    else:
        print("No features selected.")

if __name__ == "__main__":
    main()
