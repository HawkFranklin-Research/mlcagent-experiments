import mlca_runtime
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, brier_score_loss, roc_curve

def _load_input(obj):
    """Load a numpy array, pandas DataFrame, or scipy sparse matrix from various input forms."""
    if obj is None:
        return None
    # If already a data container, return as-is
    if hasattr(obj, "shape") or isinstance(obj, (pd.DataFrame, np.ndarray)):
        return obj
    # Try joblib (for .joblib, .pkl, .npy, etc.)
    try:
        import joblib
        loaded = joblib.load(obj)
        if hasattr(loaded, "shape") or isinstance(loaded, (pd.DataFrame, np.ndarray)):
            return loaded
    except Exception:
        pass
    # Try pandas read_csv (for CSV files)
    try:
        return pd.read_csv(obj)
    except Exception:
        return None

def main():
    inputs = mlca_runtime.inputs()
    
    # Retrieve validation data
    X_val = _load_input(inputs.get("X_val"))
    y_val = _load_input(inputs.get("y_val"))
    if X_val is None or y_val is None:
        val_pair = inputs.get("validation")
        if val_pair is not None:
            if isinstance(val_pair, (list, tuple)) and len(val_pair) == 2:
                X_val = _load_input(val_pair[0])
                y_val = _load_input(val_pair[1])
            else:
                # Assume it's a dict-like with X and y
                X_val = _load_input(val_pair.get("X") if hasattr(val_pair, "get") else None)
                y_val = _load_input(val_pair.get("y") if hasattr(val_pair, "get") else None)
    if X_val is None or y_val is None:
        raise ValueError("Validation data (X_val, y_val) not found in inputs.")
    
    # Identify candidate models from inputs
    models = {}
    for key, obj in inputs.items():
        if key in ("X_val", "y_val", "validation"):
            continue
        if hasattr(obj, "predict_proba"):
            models[key] = obj
        else:
            try:
                import joblib
                loaded = joblib.load(obj)
                if hasattr(loaded, "predict_proba"):
                    models[key] = loaded
            except Exception:
                pass
    if not models:
        raise ValueError("No candidate models found in inputs.")
    
    rows = []
    roc_aucs = {}
    
    for name, model in models.items():
        probas = model.predict_proba(X_val)[:, 1]
        preds = model.predict(X_val)
        
        roc_auc = roc_auc_score(y_val, probas)
        pr_auc = average_precision_score(y_val, probas)
        bal_acc = balanced_accuracy_score(y_val, preds)
        brier = brier_score_loss(y_val, probas)
        
        fpr, tpr, thresholds = roc_curve(y_val, probas)
        youden = tpr - fpr
        idx = np.argmax(youden)
        threshold = thresholds[idx]
        sens = tpr[idx]
        spec = 1 - fpr[idx]
        
        roc_aucs[name] = roc_auc
        
        for metric_name, value in [
            ("roc_auc", roc_auc),
            ("pr_auc", pr_auc),
            ("balanced_accuracy", bal_acc),
            ("brier_score", brier),
            ("sensitivity", sens),
            ("specificity", spec)
        ]:
            rows.append({"model": name, "metric": metric_name, "value": value, "threshold": threshold})
    
    df = pd.DataFrame(rows, columns=["model", "metric", "value", "threshold"])
    mlca_runtime.save_table(df, name="validation_metrics.csv")
    
    # Record ROC AUC metric for each model on validation split
    for name, value in roc_aucs.items():
        mlca_runtime.record_metric(name="roc_auc", value=value, split="val")
    
    # Determine and record best model facts
    best_name = max(roc_aucs, key=roc_aucs.get)
    best_roc = roc_aucs[best_name]
    mlca_runtime.record_fact_candidate(key="best_model", value=best_name, source="validation_metrics.csv")
    mlca_runtime.record_fact_candidate(key="best_val_roc_auc", value=best_roc, source="validation_metrics.csv")

if __name__ == "__main__":
    main()
