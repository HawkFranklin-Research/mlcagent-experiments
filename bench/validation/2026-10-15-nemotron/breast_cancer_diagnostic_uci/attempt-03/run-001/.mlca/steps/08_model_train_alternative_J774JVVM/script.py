import mlca_runtime
import json
import pickle
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

# Obtain input paths
inputs = mlca_runtime.inputs()
output_dir = mlca_runtime.output_dir()

# Set seed for reproducibility
seed = 42
mlca_runtime.set_seed(seed)

# Load protocol to confirm task details (not strictly needed for target column)
protocol_path = inputs["_protocol"]
protocol = json.loads(protocol_path.read_text())
# Target column is defined in the brief
target_col = "Diagnosis"

# Load train and validation data
train_df = pd.read_parquet(inputs["train"])
val_df = pd.read_parquet(inputs["val"])

# Separate features and target
X_train = train_df.drop(columns=[target_col])
y_train = train_df[target_col]
X_val = val_df.drop(columns=[target_col])
y_val = val_df[target_col]

# Load preprocessor and selector (already fitted)
with open(inputs["05_preprocess_fit_preprocessing_S2C0AZAN/preprocessor.pkl"], "rb") as f:
    preprocessor = pickle.load(f)
with open(inputs["06_features_select_features_WQ5SQMKZ/selector.pkl"], "rb") as f:
    selector = pickle.load(f)

# Build pipeline: preprocessing -> feature selection -> HistGradientBoostingClassifier
clf = HistGradientBoostingClassifier(random_state=seed)
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("selector", selector),
    ("clf", clf)
])

# Fit on training data using fit_record
fitted_pipeline = mlca_runtime.fit_record(pipeline, X_train, partition="train", y=y_train)

# Evaluate on validation set (binary classification -> roc_auc)
val_probs = fitted_pipeline.predict_proba(X_val)[:, 1]
val_auc = roc_auc_score(y_val, val_probs)
mlca_runtime.record_metric(name="roc_auc", value=val_auc, split="val")

# Save the full pipeline as alternative_model.pkl
mlca_runtime.save_model(fitted_pipeline, "alternative_model.pkl")

# Brief diagnostic output (allowed: up to 5 short lines)
print(f"Train shape: {X_train.shape}, Val shape: {X_val.shape}")
print(f"Validation ROC AUC: {val_auc:.4f}")
