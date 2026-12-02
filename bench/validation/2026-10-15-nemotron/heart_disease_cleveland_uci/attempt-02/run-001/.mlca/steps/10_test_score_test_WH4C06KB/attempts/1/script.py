import mlca_runtime
import pandas as pd
import numpy as np
import pickle
import json
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, recall_score, brier_score_loss

# Set seed
mlca_runtime.set_seed(42)

# Helper to load inputs
def load_input(name):
    info = mlca_runtime.inputs()[name]
    fmt = info["format"]
    path = info["name"]
    if fmt == ".parquet":
        return pd.read_parquet(path)
    if fmt == ".csv":
        return pd.read_csv(path)
    if fmt == ".json":
        with open(path, "r") as f:
            return json.load(f)
    if fmt == ".pkl":
        with open(path, "rb") as f:
            return pickle.load(f)
    raise ValueError(f"Unsupported format: {fmt}")

# Load protocol and brief info
_protocol = load_input("_protocol")
brief = _protocol.get("brief", {})
task_info = brief.get("task", {})
target_col = brief.get("columns", {}).get("target", "heart_disease_binary")
if not target_col:
    target_col = _protocol.get("task", {}).get("primary_metric", None)  # fallback, but we expect column
# Ensure we have the target column name
if not target_col:
    target_col = "heart_disease_binary"

# Load validation metrics to choose best model
try:
    val_metrics = load_input("09_validate_score_validation_F0TZ2JRG/validation_metrics.csv")
except Exception:
    val_metrics = load_input("09_validate_score_validation_F0TZ2JRG/validation_metrics.parquet")

# Determine which model has higher ROC AUC
model_choice = None
if isinstance(val_metrics, pd.DataFrame):
    # Expect columns like 'model' and 'roc_auc'
    if {"model", "roc_auc"}.issubset(set(val_metrics.columns)):
        # Pick model with max roc_auc
        idx = val_metrics["roc_auc"].idxmax()
        model_choice = str(val_metrics.loc[idx, "model"]).lower()
    else:
        # If not, assume first row is logistic
        model_choice = "logistic"
else:
    # Fallback
    model_choice = "logistic"

# Map choice to pickle names
if "alternative" in model_choice:
    model_path = "08_model_train_alternative_HWFY69EY/alternative_model.pkl"
else:
    model_path = "07_model_train_logistic_WB69K7QW/model.pkl"

# Load preprocessing artifacts
preprocessor = load_input("05_preprocess_fit_preprocessing_ZM767JFV/preprocessor.pkl")
selector = load_input("06_features_select_features_E7SF4FE3/selector.pkl")
model = load_input(model_path)

# Load test data
test_df = load_input("test")
X_test = test_df.drop(columns=[target_col])
y_test = test_df[target_col].astype(int)

# Function to apply preprocessing and selection
def prepare(X):
    Xp = preprocessor.transform(X)
    Xs = selector.transform(Xp)
    return Xs

X_test_prepared = prepare(X_test)

# Get predicted probabilities for positive class
if hasattr(model, "predict_proba"):
    y_proba = model.predict_proba(X_test_prepared)[:, 1]
else:
    # If model outputs decision function, convert to probabilities via sigmoid? Not expected.
    y_proba = model.decision_function(X_test_prepared)
    # Min-max scaling to [0,1] as fallback
    y_proba = (y_proba - y_proba.min()) / (y_proba.max() - y_proba.min())

# Determine threshold from validation data (using validation predictions if available)
try:
    val_data = load_input("09_validate_score_validation_F0TZ2JRG/validation_metrics.parquet")
except Exception:
    val_data = load_input("09_validate_score_validation_F0TZ2JRG/validation_metrics.csv")

# Expect columns: y_true and prediction column for the selected model
y_true_val = val_data["heart_disease_binary"].astype(int) if "heart_disease_binary" in val_data.columns else val_data.iloc[:, -2]
# Find prediction column that likely corresponds to our model
pred_col = None
for col in val_data.columns:
    if col not in ["heart_disease_binary", "y_true", "target"] and ("proba" in col.lower() or "pred" in col.lower()):
        pred_col = col
        break
if pred_col is None:
    # fallback: use second last column
    pred_col = val_data.columns[-2]
y_proba_val = val_data[pred_col].values

# Compute threshold that maximizes balanced accuracy (Youden's J)
thresholds = np.unique(y_proba_val)
best_thr = 0.5
best_bal = -1
for thr in thresholds:
    y_pred_val = (y_proba_val >= thr).astype(int)
    bal = balanced_accuracy_score(y_true_val, y_pred_val)
    if bal > best_bal:
        best_bal = bal
        best_thr = thr

threshold = best_thr

# Compute test metrics
y_pred = (y_proba >= threshold).astype(int)

roc_auc = roc_auc_score(y_test, y_proba)
pr_auc = average_precision_score(y_test, y_proba)
bal_acc = balanced_accuracy_score(y_test, y_pred)
sens = recall_score(y_test, y_pred)  # sensitivity = recall for positive class
spec = recall_score(y_test, y_pred, pos_label=0)  # specificity = recall for negative class
brier = brier_score_loss(y_test, y_proba)

# Bootstrap CI for ROC AUC
n_boot = 1000
boot_aucs = []
n_samples = len(y_test)
rng = np.random.default_rng(seed=42)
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

# Optional brief prints (shapes and headline)
print(f"Test set size: {X_test.shape[0]} samples")
print(f"ROC AUC (test): {roc_auc:.4f}")
