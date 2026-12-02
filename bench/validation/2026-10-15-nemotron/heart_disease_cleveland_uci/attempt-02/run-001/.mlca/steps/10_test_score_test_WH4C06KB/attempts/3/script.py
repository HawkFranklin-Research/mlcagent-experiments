import mlca_runtime
import pandas as pd
import numpy as np
import pickle
import json
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    recall_score,
    brier_score_loss,
)

# Set seed
mlca_runtime.set_seed(42)


def load_input(name: str):
    info = mlca_runtime.inputs()[name]
    if isinstance(info, dict):
        fmt = info["format"]
        path_str = info["name"]
    else:
        path_str = str(info)
        fmt = path_str.split(".")[-1] if "." in path_str else ""
        fmt = "." + fmt if fmt else ""
    if fmt == ".parquet":
        return pd.read_parquet(path_str)
    if fmt == ".csv":
        return pd.read_csv(path_str)
    if fmt == ".json":
        with open(path_str, "r") as f:
            return json.load(f)
    if fmt == ".pkl":
        with open(path_str, "rb") as f:
            return pickle.load(f)
    raise ValueError(f"Unsupported format: {fmt}")


# Load protocol and brief
_protocol = load_input("_protocol")
brief = _protocol.get("brief", {})
target_col = brief.get("columns", {}).get("target", "heart_disease_binary")
if not target_col:
    target_col = _protocol.get("task", {}).get("primary_metric", None)
if not target_col:
    target_col = "heart_disease_binary"

# Load validation metrics (CSV preferred)
try:
    val_df = load_input("09_validate_score_validation_F0TZ2JRG/validation_metrics.csv")
except Exception:
    val_df = load_input("09_validate_score_validation_F0TZ2JRG/validation_metrics.parquet")

# Identify true label column in validation data
y_true_val = None
if target_col in val_df.columns:
    y_true_val = val_df[target_col].astype(int)
else:
    # fallback: look for a column that looks like a binary label
    for col in val_df.columns:
        if val_df[col].dropna().isin([0, 1]).all():
            y_true_val = val_df[col].astype(int)
            break
if y_true_val is None:
    raise ValueError("Could not find true label column in validation metrics.")

# Identify probability columns for each model
def find_proba_col(df: pd.DataFrame, model_keyword: str):
    # prefer exact match like 'proba_logistic' or 'proba_alternative'
    for col in df.columns:
        if model_keyword in col.lower() and ("proba" in col.lower() or "pred" in col.lower()):
            return col
    # fallback: any column with 'proba'
    for col in df.columns:
        if "proba" in col.lower():
            return col
    return None

logistic_proba_col = find_proba_col(val_df, "logistic")
alternative_proba_col = find_proba_col(val_df, "alternative")

# Compute validation ROC AUC for each model if possible
val_roc_logistic = val_roc_alternative = -1
if logistic_proba_col is not None and y_true_val is not None:
    try:
        val_roc_logistic = roc_auc_score(y_true_val, val_df[logistic_proba_col])
    except Exception:
        pass
if alternative_proba_col is not None and y_true_val is not None:
    try:
        val_roc_alternative = roc_auc_score(y_true_val, val_df[alternative_proba_col])
    except Exception:
        pass

# Choose model with higher validation ROC AUC; default to logistic if tie or unavailable
if val_roc_alternative > val_roc_logistic:
    chosen_model = "alternative"
    model_path = "08_model_train_alternative_HWFY69EY/alternative_model.pkl"
    proba_col = alternative_proba_col
else:
    chosen_model = "logistic"
    model_path = "07_model_train_logistic_WB69K7QW/model.pkl"
    proba_col = logistic_proba_col

# Load preprocessing artifacts and model
preprocessor = load_input("05_preprocess_fit_preprocessing_ZM767JFV/preprocessor.pkl")
selector = load_input("06_features_select_features_E7SF4FE3/selector.pkl")
model = load_input(model_path)

# Load test data
test_df = load_input("test")
X_test = test_df.drop(columns=[target_col])
y_test = test_df[target_col].astype(int)

# Prepare test features
X_test_prepared = selector.transform(preprocessor.transform(X_test))

# Get predicted probabilities for positive class
if hasattr(model, "predict_proba"):
    y_proba = model.predict_proba(X_test_prepared)[:, 1]
else:
    # decision_function fallback: scale to [0,1]
    df_val = model.decision_function(X_test_prepared)
    min_val, max_val = df_val.min(), df_val.max()
    if max_val - min_val == 0:
        y_proba = np.full_like(df_val, 0.5)
    else:
        y_proba = (df_val - min_val) / (max_val - min_val)

# Determine threshold from validation data (maximizing balanced accuracy)
threshold = 0.5
if proba_col is not None and y_true_val is not None:
    y_proba_val = val_df[proba_col].values
    thresholds = np.unique(y_proba_val)
    best_bal = -1
    for thr in thresholds:
        y_pred_val = (y_proba_val >= thr).astype(int)
        bal = balanced_accuracy_score(y_true_val, y_pred_val)
        if bal > best_bal:
            best_bal = bal
            threshold = thr
else:
    # fallback: use 0.5
    threshold = 0.5

# Compute test metrics
y_pred = (y_proba >= threshold).astype(int)
roc_auc = roc_auc_score(y_test, y_proba)
pr_auc = average_precision_score(y_test, y_proba)
bal_acc = balanced_accuracy_score(y_test, y_pred)
sens = recall_score(y_test, y_pred)
spec = recall_score(y_test, y_pred, pos_label=0)
brier = brier_score_loss(y_test, y_proba)

# Bootstrap CI for ROC AUC (1000 resamples, seed 42)
n_boot = 1000
n_samples = len(y_test)
rng = np.random.default_rng(seed=42)
boot_aucs = []
for _ in range(n_boot):
    idx = rng.integers(0, n_samples, n_samples)
    if len(np.unique(y_test.iloc[idx])) < 2:
        boot_aucs.append(np.nan)
        continue
    boot_aucs.append(roc_auc_score(y_test.iloc[idx], y_proba[idx]))
boot_aucs = np.array(boot_aucs)
ci_low = np.nanpercentile(boot_aucs, 2.5)
ci_high = np.nanpercentile(boot_aucs, 97.5)

# Build metrics table
metrics_rows = [
    ("roc_auc", roc_auc, ci_low, ci_high),
    ("pr_auc", pr_auc, np.nan, np.nan),
    ("balanced_accuracy", bal_acc, np.nan, np.nan),
    ("sensitivity", sens, np.nan, np.nan),
    ("specificity", spec, np.nan, np.nan),
    ("brier_score", brier, np.nan, np.nan),
]
metrics_df = pd.DataFrame(metrics_rows, columns=["metric", "value", "ci_low", "ci_high"])

# Save output
output_path = mlca_runtime.save_table(metrics_df, "test_metrics.csv", caption="Test metrics with confidence intervals")

# Record metric and fact
mlca_runtime.record_metric(name="roc_auc", value=roc_auc, split="test", ci=[ci_low, ci_high])
mlca_runtime.record_fact_candidate(key="test_roc_auc", value=roc_auc, unit=None, source="test_metrics.csv")

# Brief diagnostics
print(f"Test set size: {X_test.shape[0]} samples")
print(f"ROC AUC (test): {roc_auc:.4f}")
