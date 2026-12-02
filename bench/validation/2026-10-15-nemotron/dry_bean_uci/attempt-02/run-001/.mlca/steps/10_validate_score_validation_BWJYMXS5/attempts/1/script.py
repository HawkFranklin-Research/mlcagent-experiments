import mlca_runtime
import pandas as pd
import numpy as np
import pickle
import json
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    label_binarize
)

# Set seed for reproducibility
mlca_runtime.set_seed(0)

# Retrieve input paths
inputs = mlca_runtime.inputs()
protocol_path = inputs["_protocol"]
# Load protocol (optional, used to confirm multiclass setting)
_protocol = json.loads(protocol_path.read_text())
# Outcome column name from brief (provided in the prompt)
outcome_col = "Class"

# Load validation data
val_df = pd.read_parquet(inputs["val"])
X_val = val_df.drop(columns=[outcome_col])
y_val = val_df[outcome_col]

# Load preprocessing artifacts
with open(inputs["05_preprocess_fit_preprocessing_NMVTFE8J/preprocessor.pkl"], "rb") as f:
    preprocessor = pickle.load(f)
with open(inputs["06_features_select_features_T1F90TMW/selector.pkl"], "rb") as f:
    selector = pickle.load(f)

# Transform validation data
X_pre = preprocessor.transform(X_val)
X_sel = selector.transform(X_pre)

# Load candidate models
with open(inputs["07_model_train_logistic_242TMEAW/model.pkl"], "rb") as f:
    log_model = pickle.load(f)
with open(inputs["08_model_train_alternative_DM76XGJC/alternative_model.pkl"], "rb") as f:
    alt_model = pickle.load(f)

models = {
    "logistic": log_model,
    "alternative": alt_model
}

# Prepare container for metrics
metrics_records = []

for model_name, model in models.items():
    # Predict probabilities and class labels
    proba = model.predict_proba(X_sel)
    preds = model.predict(X_sel)

    # Ensure class ordering matches
    classes = getattr(model, "classes_", None)
    if classes is None:
        # Fallback: assume alphabetical order
        classes = np.unique(y_val)
    y_bin = label_binarize(y_val, classes=classes)

    # ROC AUC (macro OVR)
    roc_auc = roc_auc_score(y_val, proba, multi_class="ovr", average="macro")

    # PR AUC (macro average of average precision per class)
    ap_scores = []
    for i in range(len(classes)):
        ap = average_precision_score(y_bin[:, i], proba[:, i])
        ap_scores.append(ap)
    pr_auc = np.mean(ap_scores)

    # Balanced accuracy
    bal_acc = balanced_accuracy_score(y_val, preds)

    # Brier score (multiclass: mean squared error between probas and one-hot)
    brier = np.mean(np.sum((proba - y_bin) ** 2, axis=1))

    # Store metrics
    for metric_name, value in [
        ("roc_auc", roc_auc),
        ("pr_auc", pr_auc),
        ("balanced_accuracy", bal_acc),
        ("brier_score", brier),
    ]:
        metrics_records.append({
            "model": model_name,
            "metric": metric_name,
            "value": float(value),
            "threshold": np.nan  # Not applicable for multiclass
        })

    # Record ROC AUC metric for this model on validation split
    mlca_runtime.record_metric(name="roc_auc", value=roc_auc, split="val")

# Build DataFrame and save
metrics_df = pd.DataFrame(metrics_records)
# Round numeric values to 4 significant digits for table output
metrics_df["value"] = metrics_df["value"].round(4)
save_path = mlca_runtime.save_table(metrics_df, "validation_metrics.csv")

# Determine best model based on highest validation ROC AUC
roc_vals = {rec["model"]: rec["value"] for rec in metrics_records if rec["metric"] == "roc_auc"}
best_model = max(roc_vals, key=roc_vals.get)
best_val_roc_auc = roc_vals[best_model]

# Record facts
mlca_runtime.record_fact_candidate(
    key="best_model",
    value=best_model,
    unit=None,
    source="validation_metrics.csv"
)
mlca_runtime.record_fact_candidate(
    key="best_val_roc_auc",
    value=best_val_roc_auc,
    unit=None,
    source="validation_metrics.csv"
)
