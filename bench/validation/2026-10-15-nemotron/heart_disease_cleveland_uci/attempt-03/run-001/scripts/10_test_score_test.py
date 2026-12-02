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
)

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()
output_dir = mlca_runtime.output_dir()

# Load protocol
protocol_json = json.loads(inputs["_protocol"].read_text())
# Outcome column from brief (could also be taken from protocol)
outcome_col = "heart_disease_binary"

# Load test data
test_df = pd.read_parquet(inputs["test"])
# Features and target
X_test = test_df.drop(columns=[outcome_col])
y_test = test_df[outcome_col].astype(int)

# Load validation data for threshold selection
val_df = pd.read_parquet(inputs["val"])
X_val = val_df.drop(columns=[outcome_col])
y_val = val_df[outcome_col].astype(int)

# Load models
with open(inputs["07_model_train_logistic_3W4KXHJ0/model.pkl"], "rb") as f:
    model_logistic = pickle.load(f)
with open(inputs["08_model_train_alternative_0QZH1MWZ/alternative_model.pkl"], "rb") as f:
    model_alt = pickle.load(f)

# Load validation metrics to choose best model
val_metrics_path = inputs["09_validate_score_validation_P9CRY7D1/validation_metrics.csv"]
val_metrics = pd.read_csv(val_metrics_path)

# Determine validation ROC AUC for each model
# Expect long format with columns: model, metric, value
if {"model", "metric", "value"}.issubset(val_metrics.columns):
    roc_val = val_metrics[val_metrics["metric"] == "roc_auc"]
    # Map model names to ROC AUC
    roc_dict = {}
    for _, row in roc_val.iterrows():
        roc_dict[row["model"]] = row["value"]
    # Get scores for logistic and alternative (assume names contain 'logistic' and 'alternative')
    def get_score(name):
        for k, v in roc_dict.items():
            if name in k.lower():
                return v
        return np.nan
    score_log = get_score("logistic")
    score_alt = get_score("alternative")
else:
    # Fallback: assume wide format with columns roc_auc_logistic, roc_auc_alternative
    score_log = val_metrics.get("roc_auc_logistic", pd.Series([np.nan])).iloc[0]
    score_alt = val_metrics.get("roc_auc_alternative", pd.Series([np.nan])).iloc[0]

# Choose model with higher validation ROC AUC (if tie, pick logistic)
if np.isnan(score_log) and np.isnan(score_alt):
    chosen_model = model_logistic  # default fallback
elif score_alt > score_log:
    chosen_model = model_alt
    chosen_name = "alternative"
else:
    chosen_model = model_logistic
    chosen_name = "logistic"

# Predict probabilities on validation set to select threshold
y_proba_val = chosen_model.predict_proba(X_val)[:, 1]

# Compute threshold that maximizes balanced accuracy on validation
thresholds = np.unique(y_proba_val)
best_thresh = 0.5
best_bal_acc = -1
for th in thresholds:
    y_pred = (y_proba_val >= th).astype(int)
    bal_acc = balanced_accuracy_score(y_val, y_pred)
    if bal_acc > best_bal_acc:
        best_bal_acc = bal_acc
        best_thresh = th

# Predict on test set
y_proba_test = chosen_model.predict_proba(X_test)[:, 1]
y_pred_test = (y_proba_test >= best_thresh).astype(int)

# Compute metrics
roc_auc = roc_auc_score(y_test, y_proba_test)
pr_auc = average_precision_score(y_test, y_proba_test)
brier = brier_score_loss(y_test, y_proba_test)
sensitivity = np.sum((y_pred_test == 1) & (y_test == 1)) / np.sum(y_test == 1) if np.sum(y_test == 1) > 0 else 0.0
specificity = np.sum((y_pred_test == 0) & (y_test == 0)) / np.sum(y_test == 0) if np.sum(y_test == 0) > 0 else 0.0
bal_acc = balanced_accuracy_score(y_test, y_pred_test)

# Bootstrap CI for ROC AUC (1000 resamples)
n_boot = 1000
rng = np.random.default_rng(seed=42)
boot_aucs = []
n_samples = len(y_test)
for _ in range(n_boot):
    idx = rng.integers(0, n_samples, n_samples)
    if len(np.unique(y_test.iloc[idx])) < 2:
        boot_aucs.append(np.nan)
        continue
    boot_aucs.append(roc_auc_score(y_test.iloc[idx], y_proba_test[idx]))
boot_aucs = np.array([x for x in boot_aucs if not np.isnan(x)])
ci_low = np.percentile(boot_aucs, 2.5) if len(boot_aucs) > 0 else np.nan
ci_high = np.percentile(boot_aucs, 97.5) if len(boot_aucs) > 0 else np.nan

# Prepare metrics table
metrics_data = [
    {"metric": "roc_auc", "value": roc_auc, "ci_low": ci_low, "ci_high": ci_high},
    {"metric": "pr_auc", "value": pr_auc, "ci_low": pr_auc, "ci_high": pr_auc},
    {"metric": "brier_score", "value": brier, "ci_low": brier, "ci_high": brier},
    {"metric": "balanced_accuracy", "value": bal_acc, "ci_low": bal_acc, "ci_high": bal_acc},
    {"metric": "sensitivity", "value": sensitivity, "ci_low": sensitivity, "ci_high": sensitivity},
    {"metric": "specificity", "value": specificity, "ci_low": specificity, "ci_high": specificity},
]
metrics_df = pd.DataFrame(metrics_data)

# Save metrics table
mlca_runtime.save_table(metrics_df, "test_metrics.csv")

# Record metric and fact
mlca_runtime.record_metric(
    name="roc_auc",
    value=roc_auc,
    split="test",
    ci=(ci_low, ci_high)
)
mlca_runtime.record_fact_candidate(
    key="test_roc_auc",
    value=roc_auc,
    unit=None,
    source="test_metrics.csv"
)

# Optional short diagnostics (max 5 lines)
print(f"Chosen model: {chosen_name}")
print(f"Test set size: {len(y_test)}")
print(f"Validation ROC AUC (logistic): {score_log:.4f}")
print(f"Validation ROC AUC (alternative): {score_alt:.4f}")
print(f"Test ROC AUC: {roc_auc:.4f} [{ci_low:.4f}, {ci_high:.4f}]")
