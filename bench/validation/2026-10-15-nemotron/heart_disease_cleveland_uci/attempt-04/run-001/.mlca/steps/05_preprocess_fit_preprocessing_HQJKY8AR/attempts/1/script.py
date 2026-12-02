import mlca_runtime
import pandas as pd
import json
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Retrieve input paths
inputs = mlca_runtime.inputs()
train_path = inputs["train"]
val_path = inputs["val"]
protocol_path = inputs["_protocol"]

# Load data
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)
protocol_json = json.loads(protocol_path.read_text())

# Determine outcome and excluded columns from _protocol
outcome_cols = []
if "outcome_columns" in protocol_json:
    outcome_cols = protocol_json["outcome_columns"]
elif "columns" in protocol_json and "target" in protocol_json["columns"]:
    target = protocol_json["columns"]["target"]
    outcome_cols = [target] if isinstance(target, str) else list(target)

excluded_cols = protocol_json.get("excluded_columns", [])

# Features: drop outcome and excluded columns
feature_cols = [c for c in train_df.columns if c not in outcome_cols and c not in excluded_cols]
X_train = train_df[feature_cols]
X_val = val_df[feature_cols]

# Identify numeric and categorical columns
numeric_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = X_train.select_dtypes(exclude=["number"]).columns.tolist()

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

# Fit preprocessor on training data
mlca_runtime.fit_record(preprocessor, X_train, partition="train", y=None)

# Transform validation data (just to check)
_ = preprocessor.transform(X_val)

# Save the fitted preprocessor
mlca_runtime.save_model(preprocessor, "preprocessor.pkl")

# Brief diagnostic output (within limits)
print(f"Train rows: {len(train_df)}")
print(f"Val rows: {len(val_df)}")
print(f"Numeric features: {len(numeric_cols)}")
print(f"Categorical features: {len(categorical_cols)}")
print(f"Outcome column(s): {outcome_cols}")
