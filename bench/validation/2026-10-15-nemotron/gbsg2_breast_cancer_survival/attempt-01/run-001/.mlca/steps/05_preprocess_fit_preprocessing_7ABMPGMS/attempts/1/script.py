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

# Load protocol JSON
with open(protocol_path, "r") as f:
    protocol = json.load(f)

# Brief information from the problem statement
brief = {
    "answers": {
        "aim": "Predict the recorded outcome using the declared features",
        "duration": "time",
        "event_column": "cens",
        "repeated_subjects": "no",
        "target": "time",
        "unit": "One subject"
    },
    "columns": {
        "duration": "time",
        "event_column": "cens",
        "target": "time"
    },
    "primary_data": "gbsg2_breast_cancer_survival",
    "task": {
        "type": "survival",
        "n_classes": None,
        "primary_metric": "c_index"
    },
    "excluded_columns": []
}

# Determine outcome columns from brief (avoid duplicates)
outcome_cols = set([
    brief["answers"]["duration"],
    brief["answers"]["event_column"],
    brief["answers"]["target"]
])

# Feature columns: all columns except outcome columns
feature_cols = [c for c in train_df.columns if c not in outcome_cols]

# Identify numeric and categorical columns
numeric_cols = train_df[feature_cols].select_dtypes(include=["number"]).columns.tolist()
categorical_cols = train_df[feature_cols].select_dtypes(include=["object", "category"]).columns.tolist()

# Define transformers
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# Build ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ],
    remainder="drop"
)

# Fit on training data using fit_record
X_train = train_df[feature_cols]
fitted_preprocessor = mlca_runtime.fit_record(preprocessor, X_train, partition="train")

# Transform validation data (just to check; not saved)
X_val = val_df[feature_cols]
_X_val_transformed = fitted_preprocessor.transform(X_val)  # noqa: F841

# Save the fitted preprocessor
mlca_runtime.save_model(fitted_preprocessor, "preprocessor.pkl")

# Print concise information (max 5 lines)
print(f"Train shape: {train_df.shape}")
print(f"Val shape: {val_df.shape}")
print(f"Numeric features: {len(numeric_cols)}")
print(f"Categorical features: {len(categorical_cols)}")
print("Preprocessor saved.")
