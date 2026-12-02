import mlca_runtime
import pandas as pd
import numpy as np
import pickle
import json
from sklearn.metrics import roc_auc_score

def main():
    mlca_runtime.set_seed(0)
    inputs = mlca_runtime.inputs()
    
    # Load data
    train_df = pd.read_parquet(inputs['train'])
    val_df = pd.read_parquet(inputs['val'])
    
    # Load protocol (to follow instruction; not used further)
    _ = json.loads(inputs['_protocol'].read_text())
    
    # Outcome column and exclusions from brief
    target = "heart_disease_binary"
    excluded = []  # as given in brief
    
    # Feature columns
    feature_cols = [c for c in train_df.columns if c != target and c not in excluded]
    X_val_raw = val_df[feature_cols]
    y_val = val_df[target]
    
    # Load preprocessing, selector, and model
    with open(inputs['05_preprocess_fit_preprocessing_ZEZ190D2/preprocessor.pkl'], 'rb') as f:
        preprocessor = pickle.load(f)
    with open(inputs['06_features_select_features_VPSS6MDZ/selector.pkl'], 'rb') as f:
        selector = pickle.load(f)
    with open(inputs['07_model_train_logistic_3W4KXHJ0/model.pkl'], 'rb') as f:
        model = pickle.load(f)
    
    # Function to compute ROC AUC on validation set given raw features
    def compute_auc(X_raw):
        X_pre = preprocessor.transform(X_raw)
        X_sel = selector.transform(X_pre)
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(X_sel)[:, 1]
        else:
            prob = model.decision_function(X_sel)
        return roc_auc_score(y_val, prob)
    
    baseline_auc = compute_auc(X_val_raw)
    
    # Permutation importance (20 repeats)
    n_repeats = 20
    importance_records = []
    for col in feature_cols:
        drops = []
        for _ in range(n_repeats):
            X_perm = X_val_raw.copy()
            perm_vals = np.random.permutation(X_perm[col].values)
            X_perm[col] = perm_vals
            auc_perm = compute_auc(X_perm)
            drops.append(baseline_auc - auc_perm)
        imp_mean = np.mean(drops)
        imp_sd = np.std(drops, ddof=1)
        importance_records.append((col, imp_mean, imp_sd))
    
    imp_df = pd.DataFrame(importance_records, columns=["feature", "importance_mean", "importance_sd"])
    imp_df = imp_df.sort_values(by="importance_mean", ascending=False).reset_index(drop=True)
    top15 = imp_df.head(15)
    
    # Round to 4 significant digits
    top15[["importance_mean", "importance_sd"]] = top15[["importance_mean", "importance_sd"]].applymap(
        lambda x: float(f"{x:.4g}")
    )
    
    # Save required output
    mlca_runtime.save_table(top15, "interpretation.csv")
    
    # Record top feature fact
    top_feature_name = top15.iloc[0]["feature"]
    mlca_runtime.record_fact_candidate(
        key="top_feature",
        value=top_feature_name,
        source="interpretation.csv"
    )
    
    # Brief diagnostics (max 5 lines)
    print(f"Validation rows: {len(val_df)}")
    print(f"Features: {len(feature_cols)}")
    print(f"Baseline ROC AUC: {baseline_auc:.4f}")
    print(f"Top feature: {top_feature_name} (mean drop {top15.iloc[0]['importance_mean']:.4g})")

if __name__ == "__main__":
    main()
