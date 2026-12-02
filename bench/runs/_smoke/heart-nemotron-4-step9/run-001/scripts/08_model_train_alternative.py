import mlca_runtime
import json
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier

# Obtain input paths
inputs = mlca_runtime.inputs()

# Load protocol to get task details
protocol_path = inputs['_protocol']
with open(protocol_path, 'r') as f:
    protocol = json.load(f)

task_type = protocol['task']['type']
target_col = protocol['columns']['target']
# exclusions are empty per protocol, but we handle generically
excluded_cols = set(protocol.get('excluded_columns', []))

# Load training and validation data
train_df = pd.read_parquet(inputs['train'])
val_df = pd.read_parquet(inputs['val'])

# Load preprocessing artifacts
preprocessor = joblib.load(inputs['05_preprocess_fit_preprocessing_1B7Y9M5Z/preprocessor.pkl'])
selector = joblib.load(inputs['06_features_select_features_R4K7EMZP/selector.pkl'])

# Set seed for reproducibility
seed = 0
mlca_runtime.set_seed(seed)

# Build pipeline: preprocessor -> selector -> HistGradientBoostingClassifier
clf = HistGradientBoostingClassifier(random_state=seed, )  # default parameters
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('selector', selector),
    ('clf', clf)
])

# Prepare training features and target
X_train = train_df.drop(columns=[target_col] + list(excluded_cols), errors='ignore')
y_train = train_df[target_col]

# Fit pipeline on training data only
mlca_runtime.fit_record(pipeline, X_train, partition='train', y=y_train)

# Save the full pipeline
mlca_runtime.save_model(pipeline, "alternative_model.pkl")

# Minimal output (allowed up to 5 short lines)
print(f"Train shape: {train_df.shape}")
print(f"Saved pipeline to alternative_model.pkl")
