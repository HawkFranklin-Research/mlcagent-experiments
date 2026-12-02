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
protocol_path = inputs["_protocol"]

# Load data
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)
protocol_json = json.loads(protocol_path.read_text())

# Outcome and excluded columns (from brief and protocol)
outcome_col = "heart_disease_binary"
excluded_cols = protocol_json.get("excluded_columns", [])

# Feature columns: exclude outcome and any excluded columns
feature_cols = [c for c in train_df.columns if c not in excluded_cols and c != outcome_col]

# Separate numeric and categorical columns
numeric_cols = train_df[feature_cols].select_dtypes(include=["number"]).columns.tolist()
categorical_cols = train_df[feature_cols].select_dtypes(include=["object", "category"]).columns.tolist()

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

# Fit on training data
X_train = train_df[feature_cols]
mlca_runtime.fit_record(preprocessor, X_train, partition="train")

# Transform validation data (just to check)
X_val = val_df[feature_cols]
X_val_transformed = preprocessor.transform(X_val)

# Brief output (shape info)
print(
    f"Features: {len(feature_cols)} | Train shape: {X_train.shape} | Val transformed shape: {X_val_transformed.shape}"
)

# Save the fitted preprocessor
mlca_runtime.save_model(preprocessor, "preprocessor.pkl")
