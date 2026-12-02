import mlca_runtime
import pandas as pd
import numpy as np
import joblib
import json
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_curve,
)

mlca_runtime.set_seed(42)

# ------ I/O ------
inputs = mlca_runtime.inputs()
out_dir = mlca_runtime.output_dir()

# ------ Protocol ------
with open(inputs["_protocol"], "r") as f:
    protocol = json.load(f)
target_col = protocol.get("columns", {}).get("target", "heart_disease_binary")

# ------ Data ------
train_df = pd.read_parquet(inputs["train"])
val_df = pd.read_parquet(inputs["val"])

X_train = train_df.drop(columns=[target_col])
y_train = train_df[target_col]
X_val = val_df.drop(columns=[target_col])
y_val = val_df[target_col]

# ------ Preprocessing ------
preprocessor = joblib.load(
    inputs["05_preprocess_fit_preprocessing_RFXK6WNH/preprocessor.pkl"]
)
selector = joblib.load(
    inputs["06_features_select_features_JNET0W3F/selector.pkl"]
)

X_train_proc = selector.transform(preprocessor.transform(X_train))
X_val_proc = selector.transform(preprocessor.transform(X_val))

# Keep as DataFrame with original index
X_train_proc = pd.DataFrame(X_train_proc, index=X_train.index)
X_val_proc = pd.DataFrame(X_val_proc, index=X_val.index)

# ------ Load candidate models ------
model_keys = [
    "07_model_train_logistic_42VG4GS4/model.pkl",
    "latest_model",
    "08_model_train_alternative_J4SWX9K6/alternative_model.pkl",
]
models = []
for k in model_keys:
    if k in inputs:
        mdl = joblib.load(inputs[k])
        # Derive a readable name
        name = k.split("/")[0] if "/" in k else k.replace(".pkl", "")
        models.append((name, mdl))

# ------ Evaluation ------
rows = []
for model_name, model in models:
    # Predict probabilities for positive class
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_val_proc)[:, 1]
    else:
        # Fallback to decision function and sigmoid
        from scipy.special import expit

        scores = model.decision_function(X_val_proc)
        proba = expit(scores)

    # ROC AUC and PR AUC
    roc_auc = roc_auc_score(y_val, proba)
    pr_auc = average_precision_score(y_val, proba)

    # Youden J threshold
    fpr, tpr, thresholds = roc_curve(y_val, proba)
    youden = tpr - fpr
    best_idx = np.argmax(youden)
    threshold = thresholds[best_idx]
    sensitivity = tpr[best_idx]
    specificity = 1 - fpr[best_idx]

    # Binary predictions at threshold
    y_pred = (proba >= threshold).astype(int)

    bal_acc = balanced_accuracy_score(y_val, y_pred)
    brier = brier_score_loss(y_val, proba)

    # Record ROC AUC metric per model
    mlca_runtime.record_metric(name="roc_auc", value=roc_auc, split="val")

    # Append rows for each metric
    for metric_name, val in [
        ("roc_auc", roc_auc),
        ("pr_auc", pr_auc),
        ("balanced_accuracy", bal_acc),
        ("brier", brier),
        ("sensitivity", sensitivity),
        ("specificity", specificity),
    ]:
        rows.append(
            {
                "model": model_name,
                "metric": metric_name,
                "value": round(float(val), 4),
                "threshold": round(float(threshold), 4),
            }
        )

# ------ Save validation metrics ------
metrics_df = pd.DataFrame(rows)
metrics_path = mlca_runtime.save_table(
    metrics_df, name="validation_metrics.csv", caption="Validation metrics for candidate models"
)

# ------ Determine best model ------
best_row = metrics_df[metrics_df["metric"] == "roc_auc"].sort_values(
    "value", ascending=False
).iloc[0]
best_model_name = best_row["model"]
best_val_roc_auc = float(best_row["value"])

# ------ Record facts ------
mlca_runtime.record_fact_candidate(
    key="best_model",
    value=best_model_name,
    unit=None,
    source="validation_metrics.csv",
)
mlca_runtime.record_fact_candidate(
    key="best_val_roc_auc",
    value=best_val_roc_auc,
    unit=None,
    source="validation_metrics.csv",
)

# ------ Brief console output ------
print(f"Loaded {len(models)} models")
print(f"Validation features shape: {X_val_proc.shape}")
print(f"Best model: {best_model_name} (ROC AUC={best_val_roc_auc:.4f})")
