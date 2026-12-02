import mlca_runtime
import pandas as pd
import numpy as np
import pickle
import json
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, brier_score_loss, roc_curve

# Set seed for reproducibility
mlca_runtime.set_seed(0)

# Get input paths
inputs = mlca_runtime.inputs()
train_path = inputs["train"]
val_path = inputs["val"]
logistic_model_path = inputs["07_model_train_logistic_4TYVGV4W/model.pkl"]
latest_model_path = inputs["latest_model"]  # alternative_model.pkl
protocol_path = inputs["_protocol"]

# Load protocol
with protocol_path.open("r") as f:
    protocol = json.load(f)

task_info = protocol.get("task", {})
outcome_col = task_info.get("target", brief.get("columns", {}).get("target") if 'brief' in locals() else None)
# fallback if not found
if outcome_col is None:
    # brief defined later, but we can define minimal brief here
    brief = {
        "answers": {
            "aim": "Predict the recorded outcome using the declared features",
            "repeated_subjects": "no",
            "target": "Diagnosis",
            "unit": "One subject"
        },
        "columns": {"target": "Diagnosis"},
        "primary_data": "breast_cancer_diagnostic_uci",
        "task": {"n_classes": 2, "primary_metric": "roc_auc", "type": "binary"},
        "excluded_columns": []
    }
    outcome_col = brief["columns"]["target"]
n_classes = task_info.get("n_classes", brief["task"]["n_classes"])
primary_metric = task_info.get("primary_metric", brief["task"]["primary_metric"])
task_type = task_info.get("type", brief["task"]["type"])

# Load data
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)

# Separate features and target
X_train = train_df.drop(columns=[outcome_col])
y_train = train_df[outcome_col]
X_val = val_df.drop(columns=[outcome_col])
y_val = val_df[outcome_col]

# Ensure binary classification
assert n_classes == 2 and task_type == "binary", "Expected binary classification"

# Helper to get probability of positive class
def get_pos_proba(model, X):
    probs = model.predict_proba(X)
    classes = model.classes_
    # Assume positive class is labeled 1; fallback to last class
    if 1 in classes:
        pos_idx = list(classes).index(1)
    else:
        pos_idx = -1
    return probs[:, pos_idx]

# Load models
with logistic_model_path.open("rb") as f:
    logistic_model = pickle.load(f)
with latest_model_path.open("rb") as f:
    alt_model = pickle.load(f)

models = {
    "logistic": logistic_model,
    "alternative": alt_model
}

# Prepare results list
rows = []

for name, model in models.items():
    # Get predicted probabilities for positive class
    y_proba = get_pos_proba(model, X_val)

    # ROC AUC
    roc_auc = roc_auc_score(y_val, y_proba)
    # PR AUC (average precision)
    pr_auc = average_precision_score(y_val, y_proba)

    # Compute ROC curve for Youden J threshold
    try:
        fpr, tpr, thresholds = roc_curve(y_val, y_proba)
        if len(thresholds) > 0:
            youden = tpr - fpr
            best_idx = np.argmax(youden)
            threshold = thresholds[best_idx]
            sensitivity = tpr[best_idx]
            specificity = 1 - fpr[best_idx]
        else:
            raise ValueError
    except Exception:
        # Fallback threshold
        threshold = 0.5
        y_pred = (y_proba >= threshold).astype(int)
        from sklearn.metrics import sensitivity_score, specificity_score
        # Compute sensitivity and specificity manually
        tn, fp, fn, tp = 0, 0, 0, 0
        for true, pred in zip(y_val, y_pred):
            if true == 0 and pred == 0:
                tn += 1
            elif true == 0 and pred == 1:
                fp += 1
            elif true == 1 and pred == 0:
                fn += 1
            elif true == 1 and pred == 1:
                tp += 1
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # Balanced accuracy at threshold
    y_pred = (y_proba >= threshold).astype(int)
    bal_acc = balanced_accuracy_score(y_val, y_pred)

    # Brier score
    brier = brier_score_loss(y_val, y_proba)

    # Append rows for each metric
    for metric, val in [
        ("roc_auc", roc_auc),
        ("pr_auc", pr_auc),
        ("balanced_accuracy", bal_acc),
        ("brier_score", brier),
        ("sensitivity", sensitivity),
        ("specificity", specificity)
    ]:
        rows.append({
            "model": name,
            "metric": metric,
            "value": round(float(val), 6),
            "threshold": round(float(threshold), 6) if metric in ["balanced_accuracy", "brier_score", "sensitivity", "specificity"] else None
        })

    # Record ROC AUC metric
    mlca_runtime.record_metric(name="roc_auc", value=roc_auc, split="val")

# Build DataFrame
metrics_df = pd.DataFrame(rows, columns=["model", "metric", "value", "threshold"])

# Save validation_metrics.csv
output_path = mlca_runtime.save_table(metrics_df, "validation_metrics.csv")

# Determine best model based on highest validation ROC AUC
roc_auc_vals = {row["model"]: row["value"] for row in rows if row["metric"] == "roc_auc"}
best_model_name = max(roc_auc_vals, key=roc_auc_vals.get)
best_val_roc_auc = roc_auc_vals[best_model_name]

# Record facts
mlca_runtime.record_fact_candidate(key="best_model", value=best_model_name, source="validation_metrics.csv")
mlca_runtime.record_fact_candidate(key="best_val_roc_auc", value=best_val_roc_auc, source="validation_metrics.csv")

# Brief console output (max 5 short lines)
print(f"Validation samples: {len(X_val)}")
print(f"Models evaluated: {len(models)}")
print(f"Best model: {best_model_name} (ROC AUC = {best_val_roc_auc:.4f})")
