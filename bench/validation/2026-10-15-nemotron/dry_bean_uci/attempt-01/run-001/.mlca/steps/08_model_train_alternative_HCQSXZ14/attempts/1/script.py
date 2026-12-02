import mlca_runtime
import pandas as pd
import pickle
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

# Set seed
mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()
train_path = inputs["train"]
val_path = inputs["val"]
preprocessor_path = inputs["05_preprocess_fit_preprocessing_MDC2359K/preprocessor.pkl"]
selector_path = inputs["06_features_select_features_P16PCF54/selector.pkl"]
protocol_path = inputs["_protocol"]

# Load data
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)

# Load preprocessing objects
with open(preprocessor_path, "rb") as f:
    preprocessor = pickle.load(f)
with open(selector_path, "rb") as f:
    selector = pickle.load(f)

# Load protocol to get target column and task info
import json
with open(protocol_path, "rb") as f:
    protocol = json.load(f)
target_col = protocol.get("task", {}).get("target", brief.get("columns", {}).get("target", "Class"))
# Fallback to brief if needed
if not target_col:
    brief = {
        "answers": {"aim": "Predict the recorded outcome using the declared features",
                    "repeated_subjects": "no",
                    "target": "Class",
                    "unit": "One subject"},
        "columns": {"target": "Class"},
        "primary_data": "dry_bean_uci",
        "task": {"type": "multiclass", "n_classes": 7, "primary_metric": "roc_auc_ovr"},
        "excluded_columns": []
    }
    target_col = brief["columns"]["target"]

# Separate features and target, preserving index
X_train = train_df.loc[:, train_df.columns != target_col]
y_train = train_df[target_col]
X_val = val_df.loc[:, val_df.columns != target_col]
y_val = val_df[target_col]

# Build pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("selector", selector),
    ("clf", HistGradientBoostingClassifier(random_state=42))
])

# Fit on training data using fit_record
fitted_pipeline = mlca_runtime.fit_record(pipeline, X_train, partition="train", y=y_train)

# Predict probabilities on validation set
val_proba = fitted_pipeline.predict_proba(X_val)
# Compute macro ROC AUC OvR
roc_auc_ovr = roc_auc_score(y_val, val_proba, multi_class="ovr", average="macro")
mlca_runtime.record_metric(name="roc_auc_ovr", value=roc_auc_ovr, split="val")

# Save the full pipeline
mlca_runtime.save_model(fitted_pipeline, "alternative_model.pkl")

# Brief output (counts and headline metric)
print(f"Train shape: {X_train.shape}")
print(f"Val shape: {X_val.shape}")
print(f"Validation ROC AUC OVR: {roc_auc_ovr:.4f}")
