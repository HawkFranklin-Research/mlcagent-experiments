import mlca_runtime
import pandas as pd
import joblib
import json
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()
train_path = inputs["train"]
val_path = inputs["val"]
preprocessor_path = inputs["05_preprocess_fit_preprocessing_1B7Y9M5Z/preprocessor.pkl"]
selector_path = inputs["06_features_select_features_R4K7EMZP/selector.pkl"]
protocol_path = inputs["_protocol"]

# Load protocol to get target and exclusions
with open(protocol_path, "r") as f:
    protocol = json.load(f)
target = protocol.get("target") or protocol.get("outcome_columns", [None])[0] or "heart_disease_binary"
exclusions = list(protocol.get("excluded_columns", []))

# Load data
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)

# Prepare features and target
def get_X_y(df):
    cols_to_drop = [c for c in exclusions + [target] if c in df.columns]
    X = df.drop(columns=cols_to_drop)
    y = df[target]
    return X, y

X_train, y_train = get_X_y(train_df)
X_val, y_val = get_X_y(val_df)

# Load preprocessing and selector
preprocessor = joblib.load(preprocessor_path)
selector = joblib.load(selector_path)

# Build pipeline
clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("selector", selector),
    ("clf", clf)
])

# Fit on training data using fit_record
fitted_pipeline = mlca_runtime.fit_record(pipeline, X_train, partition="train", y=y_train)

# Evaluate on validation set (no fitting)
val_proba = fitted_pipeline.predict_proba(X_val)[:, 1]
val_roc = roc_auc_score(y_val, val_proba)
mlca_runtime.record_metric(name="roc_auc", value=val_roc, split="val")

# Save the full pipeline
mlca_runtime.save_model(fitted_pipeline, "model.pkl")

# Brief diagnostic output (≤5 lines)
print(f"Train rows: {len(train_df)}")
print(f"Val rows: {len(val_df)}")
print(f"Validation ROC AUC: {val_roc:.4f}")
