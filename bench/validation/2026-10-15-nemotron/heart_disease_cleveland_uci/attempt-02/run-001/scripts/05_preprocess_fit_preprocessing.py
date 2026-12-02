import mlca_runtime
import pandas as pd
import json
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

# Load data
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)

# Load protocol JSON
with open(protocol_path, "r") as f:
    protocol = json.load(f)

def extract_outcome_columns(proto):
    # Try common locations for outcome column specification
    if "outcome_columns" in proto:
        cols = proto["outcome_columns"]
        return cols if isinstance(cols, list) else [cols]
    if "columns" in proto and isinstance(proto["columns"], dict):
        if "target" in proto["columns"]:
            t = proto["columns"]["target"]
            return [t] if isinstance(t, str) else list(t)
    if "target" in proto:
        t = proto["target"]
        return [t] if isinstance(t, str) else list(t)
    return []  # fallback, should not happen with valid protocol

outcome_cols = extract_outcome_columns(protocol)
excluded_cols = protocol.get("excluded_columns", [])
if isinstance(excluded_cols, str):
    excluded_cols = [excluded_cols]

# Drop outcome and any excluded columns from features
cols_to_drop = list(set(outcome_cols + excluded_cols))
X_train = train_df.drop(columns=cols_to_drop, errors="ignore")
X_val = val_df.drop(columns=cols_to_drop, errors="ignore")

# Identify numeric and categorical columns
numeric_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()

# Build preprocessing pipelines
numeric_pipe = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)
categorical_pipe = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols),
    ]
)

# Fit on training data using fit_record
fitted_preprocessor = mlca_runtime.fit_record(
    preprocessor, X_train, partition="train", y=None
)

# Transform validation data to verify (no further action needed)
_ = fitted_preprocessor.transform(X_val)

# Save the fitted preprocessor
output_dir = mlca_runtime.output_dir()
mlca_runtime.save_model(fitted_preprocessor, "preprocessor.pkl")

# Brief diagnostic output (max 5 lines)
print(f"Train rows: {len(X_train)}")
print(f"Val rows: {len(X_val)}")
print(f"Numeric columns: {len(numeric_cols)}")
print(f"Categorical columns: {len(categorical_cols)}")
print("Preprocessor fitted and saved as preprocessor.pkl")
