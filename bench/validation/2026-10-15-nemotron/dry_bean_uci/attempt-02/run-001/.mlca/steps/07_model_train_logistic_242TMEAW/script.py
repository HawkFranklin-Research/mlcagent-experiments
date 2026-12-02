import mlca_runtime
import pandas as pd
import pickle
import json
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Retrieve input paths
inputs = mlca_runtime.inputs()
train_path = inputs['train']
val_path = inputs['val']
preprocessor_path = inputs['05_preprocess_fit_preprocessing_NMVTFE8J/preprocessor.pkl']
selector_path = inputs['06_features_select_features_T1F90TMW/selector.pkl']
protocol_path = inputs['_protocol']

# Load data
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)

# Load preprocessing and selector objects
with open(preprocessor_path, 'rb') as f:
    preprocessor = pickle.load(f)
with open(selector_path, 'rb') as f:
    selector = pickle.load(f)

# Load protocol to confirm task details (not strictly needed for fitting)
protocol = json.loads(protocol_path.read_text())
_task_type = protocol.get('task', {}).get('type')
_primary_metric = protocol.get('task', {}).get('primary_metric')
_outcome_cols = protocol.get('outcome_columns', [])
_exclusions = protocol.get('excluded_columns', [])

# Target column from brief (also present in data)
target_col = 'Class'

# Separate features and target
X_train = train_df.drop(columns=[target_col])
y_train = train_df[target_col]
X_val = val_df.drop(columns=[target_col])
y_val = val_df[target_col]

# Build pipeline: preprocessing -> selector -> LogisticRegression
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('selector', selector),
    ('clf', LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000))
])

# Fit on training data using fit_record
mlca_runtime.fit_record(pipeline, X_train, partition='train', y=y_train)

# Save the full pipeline
mlca_runtime.save_model(pipeline, "model.pkl")

# Optional: compute validation ROC AUC (macro OvR) and record it
val_pred_proba = pipeline.predict_proba(X_val)
# Ensure classes order matches classifier's classes_
val_roc_auc = roc_auc_score(y_val, val_pred_proba, multi_class='ovr', average='macro')
mlca_runtime.record_metric(name='roc_auc_ovr', value=float(val_roc_auc), split='val')

# Brief console output (allowed: up to 5 short lines)
print(f"Train samples: {X_train.shape[0]}, Features: {X_train.shape[1]}")
print(f"Val samples: {X_val.shape[0]}, Features: {X_val.shape[1]}")
print(f"Validation ROC AUC OvR: {val_roc_auc:.4f}")
