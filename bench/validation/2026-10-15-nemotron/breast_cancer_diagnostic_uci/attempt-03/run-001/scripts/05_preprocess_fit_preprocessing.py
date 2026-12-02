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
train_path = inputs['train']
val_path = inputs['val']
protocol_path = inputs['_protocol']

# Load data
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)

# Load protocol JSON
protocol_json = json.loads(protocol_path.read_text())

# Outcome column from brief (provided in the task description)
outcome_col = "Diagnosis"

# Excluded columns from protocol (if any)
excluded_cols = protocol_json.get("excluded_columns", [])

# Determine feature columns (exclude outcome and any excluded columns)
feature_cols = [c for c in train_df.columns if c not in {outcome_col} and c not in set(excluded_cols)]

# Separate numeric and categorical features
X_train = train_df[feature_cols]
numeric_cols = X_train.select_dtypes(include=['number']).columns.tolist()
categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

# Define preprocessing pipelines
numeric_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Combine transformers
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_pipe, numeric_cols),
        ('cat', categorical_pipe, categorical_cols)
    ],
    remainder='drop'
)

# Fit on training data using fit_record
mlca_runtime.fit_record(preprocessor, X_train, partition='train')

# Optionally transform validation data to verify shape (not saved)
X_val = val_df[feature_cols]
_X_val_transformed = preprocessor.transform(X_val)  # noqa: F841

# Save the fitted preprocessor
mlca_runtime.save_model(preprocessor, "preprocessor.pkl")

# Brief diagnostic output (within allowed limits)
print(f"Train rows: {train_df.shape[0]}, Val rows: {val_df.shape[0]}")
print(f"Numeric features: {len(numeric_cols)}, Categorical features: {len(categorical_cols)}")
