import mlca_runtime
import pandas as pd
import pickle
import json
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()

# Load data
train_df = pd.read_parquet(inputs['train'])
val_df = pd.read_parquet(inputs['val'])

# Load preprocessing pipeline
with open(inputs['05_preprocess_fit_preprocessing_S2C0AZAN/preprocessor.pkl'], 'rb') as f:
    preprocessor = pickle.load(f)

# Load feature selector
with open(inputs['06_features_select_features_WQ5SQMKZ/selector.pkl'], 'rb') as f:
    selector = pickle.load(f)

# Load protocol to confirm target and exclusions
protocol = json.loads(inputs['_protocol'].read_text())
target_col = "Diagnosis"  # from brief and confirmed in protocol
excluded_cols = protocol.get("excluded_columns", [])

# Determine feature columns
feature_cols = [c for c in train_df.columns if c != target_col and c not in excluded_cols]

# Prepare X and y
X_train = train_df[feature_cols]
y_train = train_df[target_col]
X_val = val_df[feature_cols]
y_val = val_df[target_col]

# Build pipeline: preprocessing -> selector -> LogisticRegression
clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000)
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('selector', selector),
    ('clf', clf)
])

# Fit on training data using fit_record
fitted_pipeline = mlca_runtime.fit_record(pipeline, X_train, partition='train', y=y_train)

# Evaluate on validation set (no fitting)
val_proba = fitted_pipeline.predict_proba(X_val)[:, 1]
val_roc_auc = roc_auc_score(y_val, val_proba)
mlca_runtime.record_metric('roc_auc', val_roc_auc, split='val')

# Save the full pipeline
mlca_runtime.save_model(fitted_pipeline, 'model.pkl')

# Brief diagnostic output (≤5 lines)
print(f"Train samples: {X_train.shape[0]}, features: {X_train.shape[1]}")
print(f"Val samples: {X_val.shape[0]}, features: {X_val.shape[1]}")
print(f"Validation ROC AUC: {val_roc_auc:.4f}")
