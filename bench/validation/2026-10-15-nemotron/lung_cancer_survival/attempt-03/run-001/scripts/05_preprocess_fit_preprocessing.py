import mlca_runtime
import pandas as pd
import json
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
proto_path = inputs["_protocol"]

# Load data
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)

# Load protocol JSON
protocol = json.loads(proto_path.read_text())

# Extract outcome columns and exclusions from protocol
cols_info = protocol.get("columns", {})
duration_col = cols_info.get("duration")
event_col = cols_info.get("event_column")
target_col = cols_info.get("target")  # not used directly, but kept for completeness
excluded_cols = protocol.get("excluded_columns", [])

# Determine feature columns (exclude outcome and any excluded columns)
outcome_set = {duration_col, event_col}
feature_cols = [
    c for c in train_df.columns
    if c not in outcome_set and c not in excluded_cols
]

# Separate numeric and categorical features
numeric_cols = train_df[feature_cols].select_dtypes(include=["number"]).columns.tolist()
categorical_cols = train_df[feature_cols].select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

# Define preprocessing pipelines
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

# Fit preprocessor on training data only
X_train = train_df[feature_cols]
mlca_runtime.fit_record(preprocessor, X_train, partition="train")

# Transform validation data (just to check)
X_val = val_df[feature_cols]
X_val_transformed = preprocessor.transform(X_val)

# Brief diagnostic output (limited to a few lines)
print(f"Train shape: {train_df.shape}, Val shape: {val_df.shape}")
print(f"Number of features: {len(feature_cols)}")
print(f"Numeric: {len(numeric_cols)}, Categorical: {len(categorical_cols)}")

# Save the fitted preprocessor
mlca_runtime.save_model(preprocessor, "preprocessor.pkl")
