import mlca_runtime
import pandas as pd
import numpy as np
import pickle
import json
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    balanced_accuracy_score,
    roc_curve,
)

# Set seed for reproducibility
mlca_runtime.set_seed(0)

# Retrieve input paths
inputs = mlca_runtime.inputs()
protocol_path = inputs["_protocol"]
val_path = inputs["val"]
logistic_model_path = inputs["07_model_train_logistic_3W4KXHJ0/model.pkl"]
alternative_model_path = inputs["latest_model"]  # same as alternative_model.pkl

# Load protocol
protocol = json.loads(protocol_path.read_text())
target_col = protocol.get("columns", {}).get("target")
if target_col is None:
    # fallback to brief if needed (though brief not directly accessible)
    target_col = "heart_disease_binary"
excluded_cols = set(protocol.get("excluded_columns", []))

# Load validation data
val_df = pd.read_parquet(val_path)
feature_cols = [c for c in val_df.columns if c not in excluded_cols and c != target_col]
X_val = val_df[feature_cols]
y_val = val_df[target_col]

# Load models
with open(logistic_model_path, "rb") as f:
    logistic_model = pickle.load(f)
with open(alternative_model_path, "rb") as f:
    alternative_model = pickle.load(f)

models = {
    "logistic": logistic_model,
    "alternative": alternative_model,
}

records = []
best_model_name = None
best_roc_auc = -np.inf

for name, model in models.items():
    # Predict probabilities for positive class (binary case)
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X_val)[:, 1]
    else:
        # fallback to decision function and convert to probabilities via sigmoid (not ideal)
        from sklearn.preprocessing import MinMaxScaler
        df = model.decision_function(X_val).reshape(-1, 1)
        prob = MinMaxScaler().fit_transform(df).ravel()

    # ROC AUC and PR AUC
    roc_auc = roc_auc_score(y_val, prob)
    pr_auc = average_precision_score(y_val, prob)
    brier = brier_score_loss(y_val, prob)

    # Determine optimal threshold via Youden J
    fpr, tpr, thr = roc_curve(y_val, prob)
    youden = tpr - fpr
    idx = np.argmax(youden)
    thr_opt = thr[idx]
    sensitivity = tpr[idx]
    specificity = 1 - fpr[idx]

    # Balanced accuracy at optimal threshold
    y_pred = (prob >= thr_opt).astype(int)
    bal_acc = balanced_accuracy_score(y_val, y_pred)

    # Append metrics
    for metric_name, value in [
        ("roc_auc", roc_auc),
        ("pr_auc", pr_auc),
        ("balanced_accuracy", bal_acc),
        ("brier_score", brier),
    ]:
        records.append(
            {
                "model": name,
                "metric": metric_name,
                "value": round(float(value), 6),
                "threshold": round(float(thr_opt), 6),
            }
        )

    # Record ROC AUC metric for this model
    mlca_runtime.record_metric(name=f"roc_auc_{name}", value=float(roc_auc), split="val")

    # Track best model
    if roc_auc > best_roc_auc:
        best_roc_auc = roc_auc
        best_model_name = name

# Create and save validation metrics DataFrame
metrics_df = pd.DataFrame(records)
output_path = mlca_runtime.save_table(
    metrics_df, "validation_metrics.csv", caption="Validation metrics for candidate models"
)

# Record facts about best model
mlca_runtime.record_fact_candidate(
    key="best_model",
    value=best_model_name,
    unit=None,
    source="validation_metrics.csv",
)
mlca_runtime.record_fact_candidate(
    key="best_val_roc_auc",
    value=best_roc_auc,
    unit=None,
    source="validation_metrics.csv",
)

# Minimal diagnostics (≤5 short lines)
print(f"Validation samples: {X_val.shape[0]}")
print(f"Features used: {len(feature_cols)}")
print(f"Models evaluated: {list(models.keys())}")
print(f"Best model: {best_model_name} (val ROC AUC = {best_roc_auc:.4f})")
print(f"Metrics saved to: {output_path.name}")
