import mlca_runtime
import pandas as pd
import pickle
import json
from sklearn.feature_selection import SelectKBest, mutual_info_classif

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()

# Load training data
train_path = inputs["train"]
train_df = pd.read_parquet(train_path)

# Load protocol to confirm task details (not strictly needed for selection)
_protocol_json = json.loads(inputs["_protocol"].read_text())
# Target column from brief and protocol
target_col = "Class"

# Separate features and target
X_raw = train_df.drop(columns=[target_col])
y = train_df[target_col]

# Load the preprocessor fitted in the previous step
preproc_path = inputs["05_preprocess_fit_preprocessing_NMVTFE8J/preprocessor.pkl"]
with open(preproc_path, "rb") as f:
    preprocessor = pickle.load(f)

# Transform training features using the preprocessor
X_transformed_arr = preprocessor.transform(X_raw)
# Preserve row index and create a DataFrame (required by fit_record)
X_transformed = pd.DataFrame(
    X_transformed_arr,
    index=X_raw.index
)

# Determine number of features and k for SelectKBest
n_features = X_transformed.shape[1]
k = min(20, n_features)

# Initialize selector
selector = SelectKBest(score_func=mutual_info_classif, k=k)

# Fit selector on training data using fit_record
fitted_selector = mlca_runtime.fit_record(
    selector,
    X_transformed,
    partition="train",
    y=y
)

# Save the fitted selector as required output
mlca_runtime.save_model(fitted_selector, "selector.pkl")

# Brief diagnostic output (within allowed limits)
print(f"Train samples: {train_df.shape[0]}")
print(f"Features after preprocessing: {n_features}")
print(f"Selected k: {k}")
