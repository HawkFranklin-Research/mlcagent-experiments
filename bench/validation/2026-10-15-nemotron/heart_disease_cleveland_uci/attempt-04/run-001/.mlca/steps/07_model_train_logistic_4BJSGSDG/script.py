import mlca_runtime
import pandas as pd
import pickle
import json
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()

# Load training data
train_df = pd.read_parquet(inputs["train"])

# Load preprocessing and selection artifacts
with open(inputs["05_preprocess_fit_preprocessing_HQJKY8AR/preprocessor.pkl"], "rb") as f:
    preprocessor = pickle.load(f)
with open(inputs["06_features_select_features_NQS5MBE4/selector.pkl"], "rb") as f:
    selector = pickle.load(f)

# Load protocol to get target and excluded columns
protocol_json = json.loads(inputs["_protocol"].read_text())
target_col = protocol_json.get("target", "heart_disease_binary")  # fallback to brief
excluded_cols = set(protocol_json.get("excluded_columns", []))

# Determine feature columns (exclude target and any excluded columns)
feature_cols = [c for c in train_df.columns if c not in excluded_cols and c != target_col]

# Prepare training matrices
X_train = train_df[feature_cols]
y_train = train_df[target_col]

# Define Logistic Regression estimator
logreg = LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000, random_state=42)

# Build full pipeline: preprocessing -> selector -> classifier
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("selector", selector),
        ("clf", logreg),
    ]
)

# Fit pipeline on training data using the runtime's fit_record
mlca_runtime.fit_record(pipeline, X_train, partition="train", y=y_train)

# Save the complete pipeline as model.pkl
mlca_runtime.save_model(pipeline, "model.pkl")

# Optional brief output (counts and shapes)
print(f"Train rows: {X_train.shape[0]}, features: {X_train.shape[1]}")
print(f"Target distribution: {y_train.value_counts().to_dict()}")
