import mlca_runtime
import pandas as pd
import numpy as np
import pickle
import json
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve, balanced_accuracy_score

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()

# Load protocol to get outcome column and exclusions (though target is known from brief)
protocol_json = json.loads(inputs()["_protocol"].read_text())
target = "heart_disease_binary"  # as given in the brief
excluded_cols = protocol_json.get("excluded_columns", [])

# Load data
train_df = pd.read_parquet(inputs["train"])
val_df = pd.read_parquet(inputs["val"])

# Separate features and target
X_train = train_df.drop(columns=[target])
y_train = train_df[target]
X_val = val_df.drop(columns=[target])
y_val = val_df[target]

# Apply exclusions if any
if excluded_cols:
    X_train = X_train.drop(columns=excluded_cols, errors="ignore")
    X_val = X_val.drop(columns=excluded_cols, errors="ignore")

# Load preprocessing, selection, and model artifacts
preprocessor = pickle.load(inputs["05_preprocess_fit_preprocessing_HQJKY8AR/preprocessor.pkl"].open("rb"))
selector = pickle.load(inputs["06_features_select_features_NQS5MBE4/selector.pkl"].open("rb"))
logistic_model = pickle.load(inputs["07_model_train_logistic_4BJSGSDG/model.pkl"].open("rb"))
alt_model = pickle.load(inputs["08_model_train_alternative_N7PXGERA/alternative_model.pkl"].open("rb"))

# Build pipelines (preprocess -> selector -> model)
pipe_log = Pipeline([
    ("preprocess", preprocessor),
    ("selector", selector),
    ("model", logistic_model)
])
pipe_alt = Pipeline([
    ("preprocess", preprocessor),
    ("selector", selector),
    ("model", alt_model)
])

# Prediction probabilities on validation set
y_pred_log = pipe_log.predict_proba(X_val)[:, 1]
y_pred_alt = pipe_alt.predict_proba(X_val)[:, 1]

def compute_metrics(y_true, y_prob):
    # ROC AUC, PR AUC, Brier
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    # Threshold selection via Youden J (maximize TPR - FPR)
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    youden = tpr - fpr
    best_idx = np.argmax(youden)
    best_thr = thresholds[best_idx]
    sensitivity = tpr[best_idx]
    specificity = 1 - fpr[best_idx]
    bal_acc = (sensitivity + specificity) / 2
    # Alternatively compute via balanced_accuracy_score for verification
    y_pred_bin = (y_prob >= best_thr).astype(int)
    bal_acc_sk = balanced_accuracy_score(y_true, y_pred_bin)
    # Use the sklearn version for consistency
    bal_acc = bal_acc_sk
    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "balanced_accuracy": bal_acc,
        "threshold": best_thr
    }

metrics_log = compute_metrics(y_val, y_pred_log)
metrics_alt = compute_metrics(y_val, y_pred_alt)

# Prepare rows for validation_metrics.csv
rows = []
for model_name, metrics in [("logistic", metrics_log), ("alternative", metrics_alt)]:
    for metric_name in ["roc_auc", "pr_auc", "brier", "balanced_accuracy"]:
        value = metrics[metric_name]
        thr = metrics["threshold"] if metric_name == "balanced_accuracy" else np.nan
        rows.append({
            "model": model_name,
            "metric": metric_name,
            "value": value,
            "threshold": thr
        })

df_metrics = pd.DataFrame(rows, columns=["model", "metric", "value", "threshold"])
# Round to 4 significant digits (approx 6 decimal places for typical values)
df_metrics["value"] = df_metrics["value"].round(6)

# Save validation metrics
output_dir = mlca_runtime.output_dir()
mlca_runtime.save_table(df_metrics, "validation_metrics.csv", caption="Validation metrics for candidate models")

# Record ROC AUC metric for each model on validation split
for model_name in ["logistic", "alternative"]:
    roc_val = df_metrics[(df_metrics["model"] == model_name) & (df_metrics["metric"] == "roc_auc")]["value"].iloc[0]
    mlca_runtime.record_metric(name="roc_auc", value=float(roc_val), split="val")

# Determine best model based on validation ROC AUC
roc_df = df_metrics[df_metrics["metric"] == "roc_auc"]
best_row = roc_df.loc[roc_df["value"].idxmax()]
best_model = best_row["model"]
best_val_roc_auc = float(best_row["value"])

# Record facts
mlca_runtime.record_fact_candidate(key="best_model", value=best_model, source="validation_metrics.csv")
mlca_runtime.record_fact_candidate(key="best_val_roc_auc", value=best_val_roc_auc, source="validation_metrics.csv")

# Optional short prints (limit to <=5 lines)
print(f"Validation shapes: train {X_train.shape}, val {X_val.shape}")
print(f"Best model: {best_model} (val ROC AUC = {best_val_roc_auc:.4f})")
