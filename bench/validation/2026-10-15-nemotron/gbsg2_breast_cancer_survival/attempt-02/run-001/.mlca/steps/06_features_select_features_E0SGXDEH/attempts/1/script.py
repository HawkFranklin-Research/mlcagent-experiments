import mlca_runtime
import pandas as pd
import numpy as np
import pickle
import json
from lifelines import CoxPHFitter

def main():
    mlca_runtime.set_seed(42)
    inputs = mlca_runtime.inputs()
    
    # Load declared inputs
    train_df = pd.read_parquet(inputs['train'])
    val_df = pd.read_parquet(inputs['val'])  # read as required, not used further
    with open(inputs['05_preprocess_fit_preprocessing_PZ038K8A/preprocessor.pkl'], 'rb') as f:
        preprocessor = pickle.load(f)
    with open(inputs['05_preprocess_fit_preprocessing_PZ038K8A/manifest.json'], 'r') as f:
        manifest = json.load(f)
    with open(inputs['_protocol'], 'r') as f:
        protocol = json.load(f)
    
    # Outcome columns (from brief)
    duration_col = 'time'
    event_col = 'cens'
    
    # Separate features
    feature_cols = [c for c in train_df.columns if c not in (duration_col, event_col)]
    X_features_raw = train_df[feature_cols]
    
    # Transform features using the preprocessor
    X_features_transformed = preprocessor.transform(X_features_raw)
    if hasattr(preprocessor, 'get_feature_names_out'):
        feature_names = preprocessor.get_feature_names_out()
    else:
        feature_names = np.array(feature_cols)
    X_features_df = pd.DataFrame(X_features_transformed, columns=feature_names, index=train_df.index)
    
    # Build training dataframe for Cox (features + duration/event)
    X_train = pd.concat([X_features_df, train_df[[duration_col, event_col]]], axis=1)
    
    # Univariate Cox screening on training data
    pvals = []
    for col in feature_names:
        try:
            cph_uni = CoxPHFitter()
            df_uni = X_train[[col, duration_col, event_col]]
            cph_uni.fit(df_uni, duration_col=duration_col, event_col=event_col, show_progress=False)
            p = cph_uni.summary.loc[col, 'p']
        except Exception:
            p = 1.0
        pvals.append(p)
    pvals = np.array(pvals)
    
    # Select covariates with p < 0.10, at most 20
    mask = pvals < 0.10
    selected_idx = np.where(mask)[0]
    if len(selected_idx) > 20:
        selected_idx = np.argsort(pvals)[:20]
    selected_features = feature_names[selected_idx].tolist()
    
    # Fallback: if none selected, use all features (unlikely but safe)
    if len(selected_features) == 0:
        selected_features = feature_names.tolist()
    
    # Final training set with selected features
    X_train_sel = pd.concat([X_train[selected_features], train_df[[duration_col, event_col]]], axis=1)
    
    # Fit Cox model on training data via fit_record
    cph = CoxPHFitter()
    mlca_runtime.fit_record(cph, X_train_sel, partition='train',
                            duration_col=duration_col, event_col=event_col)
    
    # Save the selector (list of selected feature names)
    mlca_runtime.save_model(selected_features, "selector.pkl")
    
    # Brief diagnostics (max 5 lines)
    print(f"Train rows: {train_df.shape[0]}")
    print(f"Original features: {len(feature_names)}")
    print(f"Selected features: {len(selected_features)}")
    if len(selected_features) > 0:
        print(f"Min p-value among selected: {pvals[selected_idx].min():.4f}")

if __name__ == "__main__":
    main()
