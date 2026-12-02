import mlca_runtime
import pandas as pd
import pickle
import json
from sklearn.feature_selection import SelectKBest, mutual_info_classif

# Load runtime helpers
inputs = mlca_runtime.inputs()
mlca_runtime.set_seed(0)

# Read protocol (not strictly needed for column names but done as specified)
_protocol_path = inputs["_protocol"]
protocol = json.loads(_protocol_path.read_text())

# Brief information (provided in the problem statement)
brief = {
    "answers": {"aim": "Predict the recorded outcome using the declared features",
                "repeated_subjects": "no",
                "target": "heart_disease_binary",
                "unit": "One subject"},
    "columns": {"target": "heart_disease_binary"},
    "primary_data": "heart_disease_cleveland_uci",
    "task": {"type": "binary", "n_classes": 2, "primary_metric": "roc_auc"},
    "excluded_columns": []
}
target_col = brief["columns"]["target"]

# Load training and validation data
train_df = pd.read_parquet(inputs["train"])
val_df = pd.read_parquet(inputs["val"])

# Separate features and target
y_train = train_df[target_col].astype(int)
X_train_raw = train_df.drop(columns=[target_col])
X_val_raw = val_df.drop(columns=[target_col])  # not used for fitting, kept for completeness

# Load the preprocessor from the earlier step
preprocessor_path = inputs["05_preprocess_fit_preprocessing_ZEZ190D2/preprocessor.pkl"]
with open(preprocessor_path.open("rb")) as f:
    preprocessor = pickle.load(f)

# Transform training features (preserve index)
X_train_arr = preprocessor.transform(X_train_raw)
X_train = pd.DataFrame(X_train_arr, index=X_train_raw.index)

# Determine number of features and k for SelectKBest
n_features = X_train.shape[1]
k = min(20, n_features)

# Initialize selector with mutual information for classification
selector = SelectKBest(score_func=mutual_info_classif, k=k)

# Fit selector on training data using fit_record
mlca_runtime.fit_record(selector, X_train, partition="train", y=y_train)

# Save the fitted selector as required output
mlca_runtime.save_model(selector, "selector.pkl")
