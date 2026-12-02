import mlca_runtime
import pandas as pd
import json
import pickle
from sklearn.feature_selection import SelectKBest, mutual_info_classif

# Set seed for reproducibility
mlca_runtime.set_seed(0)

# Obtain input paths
inputs = mlca_runtime.inputs()
train_path = inputs["train"]
preprocessor_path = inputs["05_preprocess_fit_preprocessing_RFXK6WNH/preprocessor.pkl"]
protocol_path = inputs["_protocol"]

# Load training data
train_df = pd.read_parquet(train_path)

# Load protocol to get target column and task info
with open(protocol_path, "r") as f:
    protocol = json.load(f)
target_col = protocol["columns"]["target"]
# (task info not needed for this step, but read as declared)
_task_type = protocol["task"]["type"]

# Separate features and target
X_train_raw = train_df.drop(columns=[target_col])
y_train = train_df[target_col]

# Load the previously fitted preprocessor
with open(preprocessor_path, "rb") as f:
    preprocessor = pickle.load(f)

# Transform training features, preserving index as DataFrame
X_train_transformed_arr = preprocessor.transform(X_train_raw)
if hasattr(preprocessor, "get_feature_names_out"):
    feature_names = preprocessor.get_feature_names_out()
else:
    feature_names = [f"f{i}" for i in range(X_train_transformed_arr.shape[1])]
X_train_transformed = pd.DataFrame(
    X_train_transformed_arr,
    index=X_train_raw.index,
    columns=feature_names,
)

# Determine number of features and k for SelectKBest
n_features = X_train_transformed.shape[1]
k = min(20, n_features)

# Instantiate SelectKBest with mutual information scoring
selector = SelectKBest(score_func=mutual_info_classif, k=k)

# Fit the selector on the training data using fit_record
fitted_selector = mlca_runtime.fit_record(
    selector, X_train_transformed, partition="train", y=y_train
)

# Save the fitted selector as required output
mlca_runtime.save_model(fitted_selector, "selector.pkl")

# Brief diagnostic output (limited to a few short lines)
print(f"Train samples: {X_train.shape[0]}")
print(f"Features after preprocessing: {n_features}")
print(f"Selected k (mutual information): {k}")
