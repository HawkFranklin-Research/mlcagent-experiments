import mlca_runtime
import json
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()
train_path = inputs["train"]
val_path = inputs["val"]
protocol_path = inputs["_protocol"]

# Load protocol JSON
with open(protocol_path, "r") as f:
    protocol = json.load(f)

# Load data
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)

# Extract target and excluded columns from protocol
target_col = protocol["columns"]["target"]
excluded_cols = protocol.get("excluded_columns", [])

# Features: all columns except target and excluded
feature_cols = [c for c in train_df.columns if c not in (target_col, *excluded_cols)]

X_train = train_df[feature_cols].copy()
X_val = val_df[feature_cols].copy()

# Identify numeric and categorical columns
numeric_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()

# Define transformers
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)
categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols),
    ],
    remainder="drop",
)

# Fit on training data using fit_record
fitted_preprocessor = mlca_runtime.fit_record(
    preprocessor, X_train, partition="train"
)

# Transform validation data to check (no fitting)
_ = fitted_preprocessor.transform(X_val)

# Save the fitted preprocessor as a model
mlca_runtime.save_model(fitted_preprocessor, "preprocessor.pkl")

# Brief diagnostic output (within limits)
print(f"Train rows: {len(train_df)}")
print(f"Val rows: {len(val_df)}")
print(f"Numeric features: {len(numeric_cols)}")
print(f"Categorical features: {len(categorical_cols)}")
print(f"Target column: {target_col}")
