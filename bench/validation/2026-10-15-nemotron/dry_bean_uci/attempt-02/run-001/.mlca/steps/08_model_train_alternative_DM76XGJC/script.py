import mlca_runtime
import pandas as pd
import pickle
import json
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Retrieve input paths
inputs = mlca_runtime.inputs()
train_path = inputs['train']
preprocessor_path = inputs['05_preprocess_fit_preprocessing_NMVTFE8J/preprocessor.pkl']
selector_path = inputs['06_features_select_features_T1F90TMW/selector.pkl']
protocol_path = inputs['_protocol']

# Load training data
train_df = pd.read_parquet(train_path)

# Load preprocessing and selection objects
with open(preprocessor_path, 'rb') as f:
    preprocessor = pickle.load(f)
with open(selector_path, 'rb') as f:
    selector = pickle.load(f)

# Load protocol to get target column and exclusions
protocol = json.loads(protocol_path.read_text())
target_col = None
if isinstance(protocol, dict):
    for key in ("output_columns", "target", "outcome", "label"):
        if key in protocol:
            val = protocol[key]
            if isinstance(val, list) and val:
                target_col = val[0]
                break
            if isinstance(val, str):
                target_col = val
                break
if target_col is None:
    target_col = "Class"  # fallback as per brief
excluded = protocol.get("excluded_columns", []) if isinstance(protocol, dict) else []

# Define features and target
drop_cols = [target_col] + [c for c in excluded if c in train_df.columns]
X_train = train_df.drop(columns=drop_cols, errors='ignore')
y_train = train_df[target_col]

# Build pipeline with HistGradientBoostingClassifier
clf = HistGradientBoostingClassifier(random_state=42)
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("selector", selector),
    ("clf", clf)
])

# Fit on training data only
fitted_pipeline = mlca_runtime.fit_record(pipeline, X_train, partition="train", y=y_train)

# Save the full pipeline
mlca_runtime.save_model(fitted_pipeline, "alternative_model.pkl")

# Brief output for logging
print(f"Fitted on {X_train.shape[0]} samples, {X_train.shape[1]} features")
