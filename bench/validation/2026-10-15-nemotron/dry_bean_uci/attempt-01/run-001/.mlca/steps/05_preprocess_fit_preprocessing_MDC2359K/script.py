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

# Determine outcome column from brief (target: "Class")
outcome_col = "Class"
# Exclusions from brief (empty list)
excluded_cols = []  # could also read from protocol if needed

# Load train and validation data
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)

# Separate features and outcome
def get_features(df):
    cols_to_drop = [c for c in [outcome_col] + excluded_cols if c in df.columns]
    return df.drop(columns=cols_to_drop)

X_train = get_features(train_df)
X_val = get_features(val_df)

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
    ],
    remainder="drop",
)

# Fit on training data using fit_record
mlca_runtime.fit_record(preprocessor, X_train, partition="train")

# Transform validation data (just to check)
_ = preprocessor.transform(X_val)

# Save the fitted preprocessor
mlca_runtime.save_model(preprocessor, "preprocessor.pkl")

# Optional: print shapes (limited to a few lines)
print(f"Train features shape: {X_train.shape}")
print(f"Val features shape: {X_val.shape}")
print(f"Numeric columns: {len(numeric_cols)}")
print(f"Categorical columns: {len(categorical_cols)}")
print("Preprocessor saved.")
