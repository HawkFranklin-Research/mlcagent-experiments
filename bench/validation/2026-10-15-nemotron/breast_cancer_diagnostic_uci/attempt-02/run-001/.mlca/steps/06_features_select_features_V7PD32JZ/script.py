import mlca_runtime
import pandas as pd
import pickle
import json
from sklearn.feature_selection import SelectKBest, mutual_info_classif

mlca_runtime.set_seed(42)

inputs = mlca_runtime.inputs()
output_dir = mlca_runtime.output_dir()

# Load data
train_df = pd.read_parquet(inputs["train"])
val_df = pd.read_parquet(inputs["val"])

# Load protocol
protocol = json.loads(inputs["_protocol"].read_text())
target_col = protocol.get("columns", {}).get("target", "Diagnosis")
excluded_cols = protocol.get("excluded_columns", [])

# Prepare features and target for training
X_train_raw = train_df.drop(columns=[target_col] + excluded_cols, errors="ignore")
y_train = train_df[target_col]

# Load preprocessor
with open(inputs["05_preprocess_fit_preprocessing_RZYDA86N/preprocessor.pkl"], "rb") as f:
    preprocessor = pickle.load(f)

# Transform training features
X_train_trans = preprocessor.transform(X_train_raw)
X_train_trans_df = pd.DataFrame(X_train_trans, index=X_train_raw.index)

# Determine k for SelectKBest
n_features = X_train_trans_df.shape[1]
k = min(20, n_features)

# Initialize selector
selector = SelectKBest(score_func=mutual_info_classif, k=k)

# Fit selector on training data using fit_record
mlca_runtime.fit_record(selector, X_train_trans_df, partition="train", y=y_train)

# Save selector
mlca_runtime.save_model(selector, "selector.pkl")

# Brief output
print(f"Train samples: {len(train_df)}, features after preprocessing: {n_features}, selected k: {k}")
