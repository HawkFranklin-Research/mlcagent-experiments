import mlca_runtime
import pandas as pd
import pickle
import json
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()

# Load training and validation data
train_df = pd.read_parquet(inputs["train"])
val_df = pd.read_parquet(inputs["val"])

# Load protocol to get exclusions (if any)
protocol_json = json.loads(inputs["_protocol"].read_text())
exclusions = protocol_json.get('excluded_columns', [])

# Target column from brief
target_col = "Diagnosis"

# Prepare feature matrices (drop target and excluded columns)
drop_cols = [target_col] + exclusions
X_train = train_df.drop(columns=drop_cols, errors='ignore')
y_train = train_df[target_col]
X_val = val_df.drop(columns=drop_cols, errors='ignore')
y_val = val_df[target_col]

# Load preprocessing and selection artifacts
with open(inputs["05_preprocess_fit_preprocessing_RZYDA86N/preprocessor.pkl"], 'rb') as f:
    preprocessor = pickle.load(f)
with open(inputs["06_features_select_features_V7PD32JZ/selector.pkl"], 'rb') as f:
    selector = pickle.load(f)

# Build pipeline: preprocessing -> selection -> HistGradientBoostingClassifier
clf = HistGradientBoostingClassifier(random_state=42)
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("selector", selector),
    ("clf", clf)
])

# Fit pipeline on training data only
mlca_runtime.fit_record(pipeline, X_train, partition='train', y=y_train)

# Save the full pipeline as the alternative model
mlca_runtime.save_model(pipeline, "alternative_model.pkl")

# Evaluate on validation set (no fitting) and record metric
val_pred_proba = pipeline.predict_proba(X_val)[:, 1]
val_auc = roc_auc_score(y_val, val_pred_proba)
mlca_runtime.record_metric(name='roc_auc', value=val_auc, split='val')

# Brief diagnostic output (limited to a few short lines)
print(f"Train samples: {X_train.shape[0]}, features: {X_train.shape[1]}")
print(f"Val samples: {X_val.shape[0]}, features: {X_val.shape[1]}")
print(f"Validation ROC‑AUC: {val_auc:.4f}")
