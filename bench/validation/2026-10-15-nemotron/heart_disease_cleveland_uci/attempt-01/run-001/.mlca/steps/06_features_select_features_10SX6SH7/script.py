import mlca_runtime
import pandas as pd
import joblib
from sklearn.feature_selection import SelectKBest, mutual_info_classif
import json

mlca_runtime.set_seed(42)

inputs = mlca_runtime.inputs()
train_path = inputs["train"]
val_path = inputs["val"]
preprocessor_path = inputs["05_preprocess_fit_preprocessing_RKZH24EE/preprocessor.pkl"]
protocol_path = inputs["_protocol"]

# Load data
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)

# Load protocol to confirm target column (optional)
with open(protocol_path, "r") as f:
    protocol = json.load(f)
target_col = protocol.get("columns", {}).get("target", "heart_disease_binary")

# Load preprocessor (already fitted)
preprocessor = joblib.load(preprocessor_path)

# Transform training data, preserving index
X_train_transformed = preprocessor.transform(train_df)
if hasattr(preprocessor, "get_feature_names_out"):
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = [f"f{i}" for i in range(X_train_transformed.shape[1])]
else:
    feature_names = [f"f{i}" for i in range(X_train_transformed.shape[1])]
X_train = pd.DataFrame(X_train_transformed, index=train_df.index, columns=feature_names)

y_train = train_df[target_col]

# Determine k for SelectKBest
n_features = X_train.shape[1]
k = min(20, n_features)

# Instantiate selector
selector = SelectKBest(score_func=mutual_info_classif, k=k)

# Fit using fit_record on training partition only
mlca_runtime.fit_record(selector, X_train, partition="train", y=y_train)

# Save the selector model
mlca_runtime.save_model(selector, "selector.pkl")

# Brief diagnostic output (within limits)
print(f"Train rows: {train_df.shape[0]}")
print(f"Features after preprocessing: {X_train.shape[1]}")
print(f"Selected features (k): {k}")
