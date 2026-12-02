import mlca_runtime
import pandas as pd
import joblib
import json
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()
train_path = inputs["train"]
val_path = inputs["val"]
preprocessor_path = inputs["05_preprocess_fit_preprocessing_RKZH24EE/preprocessor.pkl"]
preprocess_manifest_path = inputs["05_preprocess_fit_preprocessing_RKZH24EE/manifest.json"]
selector_path = inputs["06_features_select_features_10SX6SH7/selector.pkl"]
selector_manifest_path = inputs["06_features_select_features_10SX6SH7/manifest.json"]
protocol_path = inputs["_protocol"]

# Load protocol to get target column and task info
with open(protocol_path, "r") as f:
    protocol = json.load(f)
target_col = protocol["columns"]["target"]
# (excluded_columns are empty per protocol; not needed)

# Load training data
train_df = pd.read_parquet(train_path)
# Separate features and target
X_train = train_df.drop(columns=[target_col])
y_train = train_df[target_col]

# Load preprocessor and selector (both fitted earlier)
preprocessor = joblib.load(preprocessor_path)
selector = joblib.load(selector_path)

# Build pipeline: preprocessing -> selector -> LogisticRegression
clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000)
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("selector", selector),
    ("clf", clf)
])

# Fit on training data using fit_record (preserves index, does not touch validation/test)
mlca_runtime.fit_record(pipeline, X_train, partition="train", y=y_train)

# Save the full pipeline as model.pkl
saved_model_path = mlca_runtime.save_model(pipeline, "model.pkl")
# Optional: short confirmation line (no numbers)
print("Model fitted and saved.")
