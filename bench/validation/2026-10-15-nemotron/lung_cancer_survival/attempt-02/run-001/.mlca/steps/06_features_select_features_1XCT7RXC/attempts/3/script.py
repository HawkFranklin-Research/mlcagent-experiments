import mlca_runtime
import pandas as pd
import pickle
import json
from lifelines import CoxPHFitter

def main():
    mlca_runtime.set_seed(42)
    inputs = mlca_runtime.inputs()
    
    # Load training data
    train_df = pd.read_parquet(inputs['train'])
    
    # Load preprocessor from previous step
    with open(inputs['05_preprocess_fit_preprocessing_ZGRZZ0GN/preprocessor.pkl'], 'rb') as f:
        preprocessor = pickle.load(f)
    
    # Load manifest and protocol (read to satisfy interface)
    with open(inputs['05_preprocess_fit_preprocessing_ZGRZZ0GN/manifest.json'], 'rb') as f:
        _ = json.load(f)
    with open(inputs['_protocol'], 'rb') as f:
        _ = json.load(f)
    
    # Outcome columns as defined in the brief
    duration_col = "time"
    event_col = "status"
    
    # Separate features and outcome
    X_raw = train_df.drop(columns=[duration_col, event_col], errors='ignore')
    
    # Apply preprocessing
    X_proc = preprocessor.transform(X_raw)
    
    # Derive feature names after transformation
    if hasattr(preprocessor, "get_feature_names_out"):
        try:
            feature_names = preprocessor.get_feature_names_out()
        except Exception:
            feature_names = [f"x{i}" for i in range(X_proc.shape[1])]
    else:
        if isinstance(X_proc, pd.DataFrame):
            feature_names = X_proc.columns.tolist()
        else:
            feature_names = [f"x{i}" for i in range(X_proc.shape[1])]
    
    # Ensure we work with a DataFrame
    if isinstance(X_proc, pd.DataFrame):
        pass  # already DataFrame
    else:
        X_proc = pd.DataFrame(X_proc, index=X_raw.index, columns=feature_names)
    
    # Univariate Cox p-values for each feature
    pvals = {}
    for col in X_proc.columns:
        df_temp = X_proc[[col]].copy()
        df_temp[duration_col] = train_df[duration_col]
        df_temp[event_col] = train_df[event_col]
        cph = CoxPHFitter(penalizer=0)
        try:
            # fit_record will call cph.fit(df_temp, duration_col=duration_col, event_col=event_col)
            _ = mlca_runtime.fit_record(cph, X=df_temp, partition='train')
            p = cph.summary.loc[col, 'p']
        except Exception:
            p = 1.0
        pvals[col] = p
    
    # Select features with p < 0.10, keep at most 20 (lowest p-values)
    selected = [col for col, p in pvals.items() if p < 0.10]
    selected.sort(key=lambda c: pvals[c])
    if len(selected) > 20:
        selected = selected[:20]
    # Fallback: if none pass threshold, take top 20 by smallest p
    if len(selected) == 0:
        selected = sorted(pvals, key=pvals.get)[:20]
    
    # Fit final Cox model on selected features
    if len(selected) > 0:
        X_sel = X_proc[selected].copy()
        X_sel[duration_col] = train_df[duration_col]
        X_sel[event_col] = train_df[event_col]
        final_cph = CoxPHFitter(penalizer=0)
        _ = mlca_runtime.fit_record(final_cph, X=X_sel, partition='train')
    else:
        final_cph = None
    
    # Assemble selector object to be saved
    selector = {
        'preprocessor': preprocessor,
        'selected_features': selected,
        'cox_model': final_cph
    }
    
    # Save the selector model
    mlca_runtime.save_model(selector, "selector.pkl")
    
    # Brief console output (limited to a few lines)
    print(f"Train rows: {X_proc.shape[0]}, features after preprocessing: {X_proc.shape[1]}")
    print(f"Selected features: {len(selected)}")
    if selected:
        print(f"Example selected: {selected[:5]}")

if __name__ == "__main__":
    main()
