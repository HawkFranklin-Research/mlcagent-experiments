import mlca_runtime
import pandas as pd
import numpy as np
import pickle
import json
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve

mlca_runtime.set_seed(42)

# Retrieve inputs
inputs = mlca_runtime.inputs()
val_path = inputs["val"]
logistic_model_path = inputs["07_model_train_logistic_WB69K7QW/model.pkl"]
alternative_model_path = inputs["08_model_train_alternative_HWFY69EY/alternative_model.pkl"]
protocol_path = inputs["_protocol"]

# Load validation data
df_val = pd.read_parquet(val_path)

# Determine target column from brief and _protocol
with open(protocol_path, "r") as f:
    protocol = json.load(f)
target = protocol.get("task", {}).get("target")
if not target:
    # Fallback to brief description
    target = "heart_disease_binary"

# Separate features and outcome
X_val = df_val.drop(columns=[target])
y_val = df_val[target]

# Helper to compute metrics for a model
def evaluate_model(model_name, model_path):
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    # Predict probabilities (model is a pipeline expecting raw features)
    proba = model.predict_proba(X_val)[:, 1]
    # ROC AUC
    roc_auc = roc_auc_score(y_val, proba)
    # PR AUC
    pr_auc = average_precision_score(y_val, proba)
    # Threshold selection via Youden J (validation only)
    fpr, tpr, thresholds = roc_curve(y_val, proba)
    youden = tpr - fpr
    best_idx = np.argmax(youden)
    threshold = thresholds[best_idx]
    sensitivity = tpr[best_idx]
    specificity = 1 - fpr[best_idx]
    balanced_acc = (sensitivity + specificity) / 2
    # Brier score
    brier = brier_score_loss(y_val, proba)
    return {
        "model": model_name,
        "metrics": [
            ("roc_auc", roc_auc, None),
            ("pr_auc", pr_auc, None),
            ("balanced_accuracy", balanced_acc, threshold),
            ("brier_score", brier, None)
        ]
    }

# Evaluate both candidate models
results = []
results.append(evaluate_model("logistic", logistic_model_path))
results.append(evaluate_model("alternative", alternative_model_path))

# Build flat DataFrame for saving
rows = []
for res in results:
    model_name = res["model"]
    for metric_name, value, thresh in res["metrics"]:
        rows.append({
            "model": model_name,
            "metric": metric_name,
            "value": round(float(value), 6) if value is not None else None,
            "threshold": round(float(thresh), 6) if thresh is not None else None
        })
metrics_df = pd.DataFrame(rows)

# Save validation metrics
output_path = mlca_runtime.save_table(metrics_df, "validation_metrics.csv", caption="Validation metrics for candidate models")

# Determine best model by ROC AUC
roc_rows = metrics_df[metrics_df["metric"] == "roc_auc"]
if not roc_rows.empty:
    best_idx = roc_rows["value"].idxmax()
    best_model = roc_rows.loc[best_idx, "model"]
    best_val_roc_auc = float(roc_rows.loc[best_idx, "value"])
else:
    best_model = ""
    best_val_roc_auc = 0.0

# Record metrics for each model (namespaced)
for res in results:
    model_name = res["model"]
    for metric_name, value, _ in res["metrics"]:
        if metric_name == "roc_auc":
            mlca_runtime.record_metric(
                name=f"roc_auc_{model_name}",
                value=float(value),
                split="val"
            )

# Record facts
mlca_runtime.record_fact_candidate(
    key="best_model",
    value=best_model,
    source="validation_metrics.csv"
)
mlca_runtime.record_fact_candidate(
    key="best_val_roc_auc",
    value=best_val_roc_auc,
    source="validation_metrics.csv"
)

# Brief console output (max 5 lines)
print(f"Validation samples: {len(df_val)}")
print(f"Best model: {best_model} (ROC AUC = {best_val_roc_auc:.4f})")
