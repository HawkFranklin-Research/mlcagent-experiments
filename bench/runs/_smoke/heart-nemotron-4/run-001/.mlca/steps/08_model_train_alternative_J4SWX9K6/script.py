import mlca_runtime
import json
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

# Set seed
mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()

# Load data
train_df = pd.read_parquet(inputs["train"])
val_df = pd.read_parquet(inputs["val"])

# Load protocol to get target and excluded columns
with open(inputs["_protocol"], "r") as f:
    protocol = json.load(f)

target_col = protocol.get("columns", {}).get("target")
if target_col is None:
    # fallback to brief if needed
    target_col = protocol.get("brief", {}).get("columns", {}).get("target")
excluded_cols = set(protocol.get("excluded_columns", []))

# Determine feature columns
feature_cols = [c for c in train_df.columns if c not in excluded_cols and c != target_col]

# Split features and target
X_train = train_df[feature_cols]
y_train = train_df[target_col]
X_val = val_df[feature_cols]
y_val = val_df[target_col]

# Load preprocessor and selector fitted in previous steps
preprocessor = joblib.load(inputs["05_preprocess_fit_preprocessing_RFXK6WNH/preprocessor.pkl"])
selector = joblib.load(inputs["06_features_select_features_JNET0W3F/selector.pkl"])

# Build pipeline (preprocessor and selector are already fitted; fitting again on train is acceptable)
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("selector", selector),
    ("clf", HistGradientBoostingClassifier(random_state=42))
])

# Fit pipeline on training data using fit_record
fitted_pipeline = mlca_runtime.fit_record(pipeline, X_train, partition="train", y=y_train)

# Save the full pipeline as alternative_model.pkl
mlca_runtime.save_model(fitted_pipeline, "alternative_model.pkl")

# Optional: evaluate on validation set and record metric
val_probs = fitted_pipeline.predict_proba(X_val)[:, 1]
val_roc_auc = roc_auc_score(y_val, val_probs)
mlca_runtime.record_metric("roc_auc", val_roc_auc, "val")

# Brief diagnostic output (within allowed limits)
print(f"Train samples: {X_train.shape[0]}, Features: {X_train.shape[1]}")
print(f"Val samples: {X_val.shape[0]}")
print(f"Validation ROC AUC: {val_roc_auc:.4f}")
