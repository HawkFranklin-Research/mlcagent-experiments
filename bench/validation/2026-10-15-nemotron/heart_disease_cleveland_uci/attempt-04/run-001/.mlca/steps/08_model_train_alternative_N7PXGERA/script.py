import mlca_runtime
import pandas as pd
import pickle
import json
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_hist_gradient_boosting  # noqa
from sklearn.ensemble import HistGradientBoostingClassifier

# Obtain input paths
inputs = mlca_runtime.inputs()
train_path = inputs['train']
val_path = inputs['val']
preprocessor_path = inputs['05_preprocess_fit_preprocessing_HQJKY8AR/preprocessor.pkl']
selector_path = inputs['06_features_select_features_NQS5MBE4/selector.pkl']
protocol_path = inputs['_protocol']

# Load data
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)

# Load preprocessing artifacts
with open(preprocessor_path, 'rb') as f:
    preprocessor = pickle.load(f)
with open(selector_path, 'rb') as f:
    selector = pickle.load(f)

# Load protocol to get target and excluded columns
protocol = json.loads(protocol_path.read_text())
outcome_columns = protocol.get('outcome_columns', [])
if not outcome_columns:
    # fallback if key differs
    outcome_columns = protocol.get('target', [])
target = outcome_columns[0] if outcome_columns else 'heart_disease_binary'
excluded_columns = protocol.get('excluded_columns', [])

# Prepare features and target for training
X_train = train_df.drop(columns=[target] + excluded_columns, errors='ignore')
y_train = train_df[target]

# Set seed for reproducibility
seed = 0
mlca_runtime.set_seed(seed)

# Build pipeline: preprocess -> select -> HistGradientBoostingClassifier
model = HistGradientBoostingClassifier(random_state=seed)
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('selector', selector),
    ('model', model)
])

# Fit on training data only
mlca_runtime.fit_record(pipeline, X_train, partition='train', y=y_train)

# Save the full pipeline as required output
mlca_runtime.save_model(pipeline, 'alternative_model.pkl')

# Brief diagnostic output (within limits)
print(f"Train shape: {train_df.shape}")
print(f"Val shape: {val_df.shape}")
print("Saved alternative_model.pkl")
