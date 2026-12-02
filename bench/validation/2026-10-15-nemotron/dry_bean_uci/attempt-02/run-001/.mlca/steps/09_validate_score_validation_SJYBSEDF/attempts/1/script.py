import mlca_runtime
import pickle
import pandas as pd
import numpy as np
import json
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_curve
)

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Retrieve input paths
inputs = mlca_runtime.runtime.inputs() if hasattr(mlca_runtime, 'runtime') else mlca_runtime.inputs()
# Actually mlca_runtime.inputs() is a function
inputs = mlca_runtime.inputs()

# Load validation data
val_path = inputs["val"]
val_df = pd.read_parquet(val_path)

# Target column from brief
target_col = "Class"
y_true = val_df[target_col].values
X_raw = val_df.drop(columns=[target_col])

# Load preprocessing artifacts
with open(inputs["05_preprocess_fit_preprocessing_NMVTFE8J/preprocessor.pkl"], "rb") as f:
    preprocessor = pickle.load(f)
with open(inputs["06_features_select_features_T1F90TMW/selector.pkl"], "rb") as f:
    selector = pickle.load(f)

# Load candidate models
model_paths = {
    "logistic": inputs["07_model_train_logistic_242TMEAW/model.pkl"],
    "alternative": inputs["08_model_train_alternative_DM76XGJC/alternative_model.pkl"]
}
models = {}
for name, p in model_paths.items():
    with open(p, "rb") as f:
        models[name] = pickle.load(f)

# Load protocol to determine task type
protocol_raw = inputs["_protocol"].read_text()
protocol = json.loads(protocol_raw)
task_type = protocol.get("task", {}).get("type", brief.get("task", {}).get("type", "binary"))
# brief variable not defined; we can also get from inputs? We'll rely on protocol.
if not task_type:
    # fallback to brief if available via inputs? Not provided; assume binary
    task_type = "binary"

n_classes = protocol.get("task", {}).get("n_classes", 2)

# Helper to transform data
def transform_data(X):
    X_pre = preprocessor.transform(X)
    X_sel = selector.transform(X_pre)
    return X_sel

# Prepare container for metrics rows
metrics_rows = []

# Evaluate each model
for model_name, model in models.items():
    X_proc = transform_data(X_raw)
    # Get predictions
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_proc)
    else:
        # If model does not provide probabilities, fallback to decision function? Not expected.
        raise RuntimeError(f"Model {model_name} lacks predict_proba")
    y_pred = np.argmax(y_proba, axis=1) if y_proba.shape[1] > 1 else (y_proba >= 0.5).astype(int)

    # Compute metrics based on task type
    if task_type == "binary" and n_classes == 2:
        # Binary case
        # Ensure positive class is class 1
        if y_proba.shape[1] == 2:
            y_proba_pos = y_proba[:, 1]
        else:
            y_proba_pos = y_proba.ravel()
        roc_auc = roc_auc_score(y_true, y_proba_pos)
        pr_auc = average_precision_score(y_true, y_proba_pos)
        bal_acc = balanced_accuracy_score(y_true, y_pred)
        brier = brier_score_loss(y_true, y_proba_pos)

        # Youden J threshold
        fpr, tpr, thresholds = roc_curve(y_true, y_proba_pos)
        youden = tpr - fpr
        best_idx = np.argmax(youden)
        threshold = thresholds[best_idx]
        sensitivity = tpr[best_idx]
        specificity = 1 - fpr[best_idx]

        # Append metric rows
        for metric_name, value in [
            ("roc_auc", roc_auc),
            ("pr_auc", pr_auc),
            ("balanced_accuracy", bal_acc),
            ("brier_score", brier)
        ]:
            metrics_rows.append({
                "model": model_name,
                "metric": metric_name,
                "value": round(value, 6),
                "threshold": np.nan
            })
        metrics_rows.append({
            "model": model_name,
            "metric": "sensitivity",
            "value": round(sensitivity, 6),
            "threshold": round(threshold, 6)
        })
        metrics_rows.append({
            "model": model_name,
            "metric": "specificity",
            "value": round(specificity, 6),
            "threshold": round(threshold, 6)
        })
    else:
        # Multiclass case (macro OvR)
        # Brier score requires binarized labels
        from sklearn.preprocessing import label_binarize
        classes = np.unique(y_true)
        y_true_bin = label_binarize(y_true, classes=classes)
        # If only one class present, label_binarize returns shape (n_samples,1); handle
        if y_true_bin.shape[1] == 1:
            y_true_bin = np.hstack([1 - y_true_bin, y_true_bin])

        roc_auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
        pr_auc = average_precision_score(y_true, y_proba, average="macro")
        bal_acc = balanced_accuracy_score(y_true, y_pred)
        brier = brier_score_loss(y_true_bin, y_proba)

        for metric_name, value in [
            ("roc_auc", roc_auc),
            ("pr_auc", pr_auc),
            ("balanced_accuracy", bal_acc),
            ("brier_score", brier)
        ]:
            metrics_rows.append({
                "model": model_name,
                "metric": metric_name,
                "value": round(value, 6),
                "threshold": np.nan
            })
        # No threshold-based metrics for multiclass

# Build DataFrame and save
metrics_df = pd.DataFrame(metrics_rows, columns=["model", "metric", "value", "threshold"])
# Limit to 50 rows, 12 columns as per contract (already small)
metrics_df = metrics_df.head(50)
output_dir = mlca_runtime.output_dir()
output_path = output_dir / "validation_metrics.csv"
mlca_runtime.save_table(metrics_df, "validation_metrics.csv")

# Record ROC AUC metric for each model (for later use)
for model_name in models.keys():
    # Extract ROC AUC value from metrics_df
    roc_val = metrics_df.loc[
        (metrics_df["model"] == model_name) & (metrics_df["metric"] == "roc_auc"), "value"
    ].values
    if len(roc_val) > 0:
        mlca_runtime.record_metric(name="roc_auc", value=float(roc_val[0]), split="val")

# Determine best model based on highest validation ROC AUC
best_row = metrics_df[metrics_df["metric"] == "roc_auc"].sort_values("value", ascending=False).iloc[0]
best_model_name = best_row["model"]
best_val_roc_auc = float(best_row["value"])

# Record facts
mlca_runtime.record_fact_candidate(
    key="best_model",
    value=best_model_name,
    unit=None,
    source="validation_metrics.csv"
)
mlca_runtime.record_fact_candidate(
    key="best_val_roc_auc",
    value=best_val_roc_auc,
    unit=None,
    source="validation_metrics.csv"
)

# Minimal printed output (allowed)
print(f"Validation set size: {len(val_df)}")
print(f"Evaluated {len(models)} candidate models")
