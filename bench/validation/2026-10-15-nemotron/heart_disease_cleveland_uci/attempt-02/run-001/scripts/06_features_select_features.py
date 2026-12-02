import mlca_runtime
import pandas as pd
import pickle
import json
from sklearn.feature_selection import SelectKBest, mutual_info_classif

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()

# Load protocol to confirm task and target (though target is known from brief)
with open(inputs['_protocol'], 'r') as f:
    protocol = json.load(f)
# Expected target from brief and protocol
target_col = brief_target = "heart_disease_binary"  # from brief; could also read from protocol if present

# Load training data
train_df = pd.read_parquet(inputs['train'])

# Load the previously fitted preprocessor
with open(inputs['05_preprocess_fit_preprocessing_ZM767JFV/preprocessor.pkl'], 'rb') as f:
    preprocessor = pickle.load(f)

# Apply preprocessing to training data
X_train_transformed = preprocessor.transform(train_df)
# Ensure we keep a DataFrame with original index
if not isinstance(X_train_transformed, pd.DataFrame):
    X_train_transformed = pd.DataFrame(X_train_transformed, index=train_df.index)

# Extract target vector
y_train = train_df[target_col]

# Determine number of features and k for SelectKBest
n_features = X_train_transformed.shape[1]
k = min(20, n_features)

# Initialize selector using mutual information for classification
selector = SelectKBest(score_func=mutual_info_classif, k=k)

# Fit selector on training data using fit_record
mlca_runtime.fit_record(selector, X_train_transformed, partition="train", y=y_train)

# Save the fitted selector
mlca_runtime.save_model(selector, "selector.pkl")

# Optional brief output (counts and shapes)
print(f"Train shape: {train_df.shape}")
print(f"Features after preprocessing: {X_train_transformed.shape[1]}")
print(f"Selected k = {k}")
