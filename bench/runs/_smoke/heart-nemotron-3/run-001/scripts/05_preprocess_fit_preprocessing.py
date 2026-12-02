import mlca_runtime
import pandas as pd
import json
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()
train_path = inputs["train"]
val_path = inputs["val"]
proto_path = inputs["_protocol"]

# Load protocol to know target and excluded columns
with open(proto_path, "r") as f:
    protocol = json.load(f)

target_col = protocol["columns"]["target"]
excluded_cols = protocol.get("excluded_columns", [])

# Load data
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)

# Separate features (drop target and any excluded columns)
feature_cols = [c for c in train_df.columns if c not in ([target_col] + excluded_cols)]
X_train = train_df[feature_cols].copy()
X_val = val_df[feature_cols].copy()

# Identify numeric and categorical columns
numeric_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

# Build preprocessing pipeline
numeric_transformer = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols)
    ],
    remainder="drop"
)
numeric_pipe = ColumnTransformer(
    transformers=[
        ("impute", SimpleImputer(strategy="median"), numeric_cols),
        ("scale", StandardScaler(), numeric_cols)
    ],
    remainder="drop"
)

categorical_pipe = ColumnTransformer(
    transformers=[
        ("impute", SimpleImputer(strategy="most_frequent"), categorical_cols),
        ("onehot", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ],
    remainder="drop"
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols)
    ],
    remainder="drop"
)

# Fit on training data only
fitted_preprocessor = mlca_runtime.fit_record(
    preprocessor, X_train, partition="train"
)

# Optional: transform validation just to check shape (not saved)
X_val_transformed = fitted_preprocessor.transform(X_val)
print(f"Train features shape: {X_train.shape}, Val transformed shape: {X_val_transformed.shape}")

# Save the fitted preprocessor
mlca_runtime.save_model(fitted_preprocessor, "preprocessor.pkl")
