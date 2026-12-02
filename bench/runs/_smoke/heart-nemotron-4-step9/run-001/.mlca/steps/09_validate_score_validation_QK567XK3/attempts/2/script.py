import mlca_runtime
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, brier_score_loss, roc_curve

def main():
    inputs = mlca_runtime.inputs()
    
    # Retrieve validation data
    X_val = inputs.get("X_val")
    y_val = inputs.get("y_val")
    if X_val is None or y_val is None:
        val_pair = inputs.get("validation")
        if val_pair is not None:
            X_val, y_val = val_pair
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
