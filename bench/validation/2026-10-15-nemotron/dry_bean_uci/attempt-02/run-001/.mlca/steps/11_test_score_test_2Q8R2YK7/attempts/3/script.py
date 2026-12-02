import mlca_runtime
import pandas as pd
import numpy as np
import pickle
import json
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    brier_score_loss,
)
from sklearn.preprocessing import label_binarize

def main():
    mlca_runtime.set_seed(42)
    inputs = mlca_runtime.inputs()
    protocol = json.loads(inputs["_protocol"].read_text())
    target_col = protocol.get("columns", {}).get("target", "Class")
    
    # Load data
    train_df = pd.read_parquet(inputs["train"])
    val_df = pd.read_parquet(inputs["val"])
    test_df = pd.read_parquet(inputs["test"])
    
    # Load preprocessing and selection artifacts
    with open(inputs["05_preprocess_fit_preprocessing_NMVTFE8J/preprocessor.pkl"], "rb") as f:
        preprocessor = pickle.load(f)
    with open(inputs["06_features_select_features_T1F90TMW/selector.pkl"], "rb") as f:
        selector = pickle.load(f)
    
    # Choose frozen model: latest_model points to the model selected by the author
    model_path = inputs["latest_model"]
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    
    def get_X_y(df):
        X = df.drop(columns=[target_col])
        y = df[target_col]
        return X, y
    
    X_train_raw, y_train = get_X_y(train_df)
    X_val_raw, y_val = get_X_y(val_df)
    X_test_raw, y_test = get_X_y(test_df)
    
    # Helper to transform while preserving DataFrame with feature names
    def preprocess_and_select(X_raw):
        # Preprocess
        X_pre = preprocessor.transform(X_raw)
        # Get feature names after preprocessing if possible
        if hasattr(preprocessor, 'get_feature_names_out'):
            try:
                feature_names = preprocessor.get_feature_names_out(X_raw.columns)
            except Exception:
                feature_names = [f"x{i}" for i in range(X_pre.shape[1])]
        else:
            feature_names = [f"x{i}" for i in range(X_pre.shape[1])]
        X_pre_df = pd.DataFrame(X_pre, columns=feature_names, index=X_raw.index)
        # Select features
        X_sel = selector.transform(X_pre_df)
        # Get feature names after selection if possible
        if hasattr(selector, 'get_feature_names_out'):
            try:
                sel_feature_names = selector.get_feature_names_out(X_pre_df.columns)
            except Exception:
                sel_feature_names = [f"x{i}" for i in range(X_sel.shape[1])]
        else:
            sel_feature_names = [f"x{i}" for i in range(X_sel.shape[1])]
        X_sel_df = pd.DataFrame(X_sel, columns=sel_feature_names, index=X_pre_df.index)
        return X_sel_df
    
    X_train = preprocess_and_select(X_train_raw)
    X_val = preprocess_and_select(X_val_raw)
    X_test = preprocess_and_select(X_test_raw)
    
    # Predict probabilities and classes
    val_proba = model.predict_proba(X_val)
    test_proba = model.predict_proba(X_test)
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)
    
    # Determine classes
    classes = np.unique(y_train)
    
    # Metrics
    roc_auc = roc_auc_score(y_test, test_proba, multi_class="ovr", average="macro")
    pr_auc = average_precision_score(y_test, test_proba, multi_class="ovr", average="macro")
    bal_acc = balanced_accuracy_score(y_test, test_pred)
    
    # Per‑class sensitivity and specificity, then macro average
    sens_list, spec_list = [], []
    for cls in classes:
        y_true_bin = (y_test == cls).astype(int)
        y_pred_bin = (test_pred == cls).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        sens_list.append(sens)
        spec_list.append(spec)
    sens_macro = np.mean(sens_list)
    spec_macro = np.mean(spec_list)
    
    # Brier score (multiclass)
    y_test_bin = label_binarize(y_test, classes=classes)
    brier = np.mean((test_proba - y_test_bin) ** 2)
    
    # Bootstrap CI for ROC AUC (1000 resamples)
    n_boot = 1000
    n_samples = len(y_test)
    idx = np.arange(n_samples)
    boot_aucs = []
    for _ in range(n_boot):
        boot_idx = np.random.choice(idx, size=n_samples, replace=True)
        if len(np.unique(y_test.iloc[boot_idx])) < 2:
            boot_aucs.append(np.nan)
            continue
        boot_auc = roc_auc_score(
            y_test.iloc[boot_idx], test_proba[boot_idx], multi_class="ovr", average="macro"
        )
        boot_aucs.append(boot_auc)
    boot_aucs = np.array(boot_aucs)
    boot_aucs = boot_aucs[~np.isnan(boot_aucs)]
    ci_low = np.percentile(boot_aucs, 2.5)
    ci_high = np.percentile(boot_aucs, 97.5)
    
    # Prepare metrics table
    metrics = [
        ("roc_auc", roc_auc, ci_low, ci_high),
        ("pr_auc", pr_auc, np.nan, np.nan),
        ("balanced_accuracy", bal_acc, np.nan, np.nan),
        ("sensitivity", sens_macro, np.nan, np.nan),
        ("specificity", spec_macro, np.nan, np.nan),
        ("brier_score", brier, np.nan, np.nan),
    ]
    df_metrics = pd.DataFrame(metrics, columns=["metric", "value", "ci_low", "ci_high"])
    # Round to 4 significant digits (approx 6 decimal places)
    df_metrics["value"] = df_metrics["value"].round(6)
    df_metrics["ci_low"] = df_metrics["ci_low"].round(6)
    df_metrics["ci_high"] = df_metrics["ci_high"].round(6)
    
    # Save output
    mlca_runtime.save_table(df_metrics, "test_metrics.csv")
    
    # Record metric and fact
    mlca_runtime.record_metric(name="roc_auc", value=roc_auc, split="test", ci=(ci_low, ci_high))
    mlca_runtime.record_fact_candidate(key="test_roc_auc", value=roc_auc, unit=None, source="test_metrics.csv")
    
    # Minimal diagnostics
    print(f"Test samples: {n_samples}")
    print(f"ROC AUC (test): {roc_auc:.4f} [{ci_low:.4f}, {ci_high:.4f}]")

if __name__ == "__main__":
    main()
