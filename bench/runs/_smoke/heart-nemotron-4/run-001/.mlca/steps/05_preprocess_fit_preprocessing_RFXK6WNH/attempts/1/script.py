import mlca_runtime
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Set seed for reproducibility
mlca_runtime.set_seed(0)

# Obtain input paths
inputs = mlca_runtime.inputs()
train_path = inputs["train"]
val_path = inputs["val"]
protocol_path = inputs["_protocol"]

# Load data
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)
import json
with open(protocol_path, "r") as f:
    protocol = json.load(f)

# Extract target column(s) and exclusions
target_info = protocol.get("columns", {}).get("target", [])
outcome_cols = [target_info] if isinstance(target_info, str) else list(target_info)
excluded_cols = protocol.get("excluded_columns", [])
# Ensure outcome columns are excluded from features
exclude_set = set(outcome_cols) | set(excluded_cols)
feature_cols = [c for c in train_df.columns if c not in exclude_set]

# Features and targets (targets not needed for preprocessing, but kept for clarity)
X_train = train_df[feature_cols]
y_train = train_df[outcome_cols] if outcome_cols else None
X_val = val_df[feature_cols]
y_val = val_df[outcome_cols] if outcome_cols else None

# Identify numeric and categorical columns
numeric_features = [
    c for c in X_train.columns
    if pd.api.types.is_numeric_dtype(X_train[c])
]
categorical_features = [
    c for c in X_train.columns
    if c not in numeric_features
]

# Define preprocessing pipelines
numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipe, numeric_features),
        ("cat", categorical_pipe, categorical_features)
    ],
    remainder="drop"
)

# Fit on training data using fit_record (pass X as DataFrame)
mlca_runtime.fit_record(preprocessor, X_train, partition="train", y=y_train)

# Optionally transform validation data to verify (not saved)
_X_val_transformed = preprocessor.transform(X_val)

# Save the fitted preprocessor
mlca_runtime.save_model(preprocessor, "preprocessor.pkl")

# Brief diagnostic output (limited to a few lines)
print(f"Train shape: {train_df.shape}")
print(f"Val shape: {val_df.shape}")
print(f"Features used: {len(feature_cols)}")
print(f"Numeric features: {len(numeric_features)}")
print(f"Categorical features: {len(categorical_features)}")
