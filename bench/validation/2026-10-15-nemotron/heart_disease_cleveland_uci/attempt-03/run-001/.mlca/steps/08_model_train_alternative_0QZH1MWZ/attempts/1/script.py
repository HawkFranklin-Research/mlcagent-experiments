import mlca_runtime
import pandas as pd
import pickle
import json
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

# Brief provided in the prompt
brief = {
    "answers": {
        "aim": "Predict the recorded outcome using the declared features",
        "repeated_subjects": "no",
        "target": "heart_disease_binary",
        "unit": "One subject"
    },
    "columns": {"target": "heart_disease_binary"},
    "primary_data": "heart_disease_cleveland_uci",
    "task": {"type": "binary", "n_classes": 2, "primary_metric": "roc_auc"},
    "excluded_columns": []
}

def get_target_column(protocol, brief):
    if isinstance(protocol, dict):
        if 'outcome_columns' in protocol and protocol['outcome_columns']:
            cols = protocol['outcome_columns']
            if isinstance(cols, list) and len(cols) > 0:
                return cols[0]
            if isinstance(cols, str):
                return cols
        if 'target' in protocol:
            t = protocol['target']
            if isinstance(t, str):
                return t
            if isinstance(t, list) and len(t) > 0:
                return t[0]
    # fallback to brief
    try:
        return brief["columns"]["target"]
    except Exception:
        return brief["answers"]["target"]

inputs = mlca_runtime.inputs()
mlca_runtime.set_seed(42)

# Load data
train_df = pd.read_parquet(inputs['train'])
val_df = pd.read_parquet(inputs['val'])

# Load preprocessing artifacts
with open(inputs['05_preprocess_fit_preprocessing_ZEZ190D2/preprocessor.pkl'], 'rb') as f:
    preprocessor = pickle.load(f)
with open(inputs['06_features_select_features_VPSS6MDZ/selector.pkl'], 'rb') as f:
    selector = pickle.load(f)

# Determine target column from _protocol
protocol_raw = inputs['_protocol'].read_text()
protocol = json.loads(protocol_raw)
target_col = get_target_column(protocol, brief)

# Features and target
X_train = train_df.drop(columns=[target_col])
y_train = train_df[target_col]
X_val = val_df.drop(columns=[target_col])
y_val = val_df[target_col]

# Build pipeline
clf = HistGradientBoostingClassifier(random_state=42)
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('selector', selector),
    ('clf', clf)
])

# Fit on training data only
fitted_pipeline = mlca_runtime.fit_record(pipeline, X_train, partition='train', y=y_train)

# Save the full pipeline
mlca_runtime.save_model(fitted_pipeline, "alternative_model.pkl")

# Evaluate on validation set and record metric
val_proba = fitted_pipeline.predict_proba(X_val)[:, 1]
val_auc = roc_auc_score(y_val, val_proba)
mlca_runtime.record_metric(name="roc_auc", value=val_auc, split="val")
