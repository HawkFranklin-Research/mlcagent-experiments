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
paths = mlca_runtime.inputs()
train_path = paths["train"]
val_path = paths["val"]
protocol_path = paths["_protocol"]

# Load data
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)
with open(protocol_path, "r") as f:
    protocol = json.load(f)

# Determine outcome column(s)
outcome_col = protocol.get("columns", {}).get("target")
if isinstance(outcome_col, str):
    outcome_cols = [outcome_col]
elif isinstance(outcome_col, list):
    outcome_cols = outcome_col
else:
    outcome_cols = []

# Excluded columns from protocol
excluded_cols = protocol.get("excluded_columns", [])

# Features to use: all columns except outcomes and excluded
feature_cols = [c for c in train_df.columns if c not in outcome_cols and c not in excluded_cols]

# Split features and keep index
X_train = train_df[feature_cols]
X_val = val_df[feature_cols]

# Identify numeric and categorical columns
numeric_cols = X_train.select_dtypes(include="number").columns.tolist()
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
    ]
)

# Fit on training data using fit_record
mlca_runtime.fit_record(preprocessor, X_train, partition="train")

# Transform validation data just to check (no fitting)
_ = preprocessor.transform(X_val)

# Save the fitted preprocessor
output_dir = mlca_runtime.output_dir()
model_path = mlca_runtime.save_model(preprocessor, "preprocessor.pkl")

# Brief diagnostic output (within allowed limits)
print(f"Features: {len(feature_cols)} (num:{len(numeric_cols)}, cat:{len(categorical_cols)})")
print(f"Train shape: {X_train.shape}, Val shape: {X_val.shape}")
