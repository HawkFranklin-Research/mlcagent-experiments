import mlca_runtime
import pandas as pd
import json
import cloudpickle as pickle
import numpy as np
from sklearn.feature_selection import SelectKBest, mutual_info_classif

def main():
    # Set seed for reproducibility
    mlca_runtime.set_seed(42)

    # Obtain input paths
    inputs = mlca_runtime.inputs()
    train_path = inputs["train"]
    preprocessor_path = inputs["05_preprocess_fit_preprocessing_KXYM7G4A/preprocessor.pkl"]
    protocol_path = inputs["_protocol"]

    # Load protocol to get task info and target column
    with open(protocol_path, 'r') as f:
        protocol = json.load(f)
    outcome_col = protocol.get("columns", {}).get("target")
    excluded_cols = protocol.get("excluded_columns", [])

    # Load training data
    train_df = pd.read_parquet(train_path)

    # Separate features and target
    y = train_df[outcome_col]
    X = train_df.drop(columns=[outcome_col] + excluded_cols, errors='ignore')

    # Load preprocessor
    with open(preprocessor_path, 'rb') as f:
        preprocessor = pickle.load(f)

    # Apply preprocessing
    X_transformed = preprocessor.transform(X)

    # Determine number of features and k for SelectKBest
    n_features = X_transformed.shape[1]
    k = min(20, n_features)

    # Initialize selector (mutual information for classification)
    selector = SelectKBest(score_func=mutual_info_classif, k=k)

    # Create a DataFrame with generic column names for fit_record compatibility
    X_transformed_df = pd.DataFrame(
        X_transformed,
        columns=[f"f{i}" for i in range(n_features)]
    )

    # Fit selector on training data using fit_record
    selector_fitted = mlca_runtime.fit_record(
        selector,
        X_transformed_df,
        partition="train",
        y=y.values  # ensure numpy array
    )

    # Save the fitted selector
    mlca_runtime.save_model(selector_fitted, "selector.pkl")

    # Brief diagnostic output (allowed ≤5 lines)
    print(f"Training samples: {train_df.shape[0]}")
    print(f"Features after preprocessing: {X_transformed.shape[1]}")
    print(f"SelectKBest k: {k}")

if __name__ == "__main__":
    main()
