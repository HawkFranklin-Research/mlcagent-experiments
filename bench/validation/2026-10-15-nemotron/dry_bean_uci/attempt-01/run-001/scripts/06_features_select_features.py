import mlca_runtime
import pandas as pd
import pickle
import json
from sklearn.feature_selection import SelectKBest, mutual_info_classif

def main():
    # Obtain input paths
    inputs = mlca_runtime.inputs()
    train_path = inputs["train"]
    preprocessor_path = inputs["05_preprocess_fit_preprocessing_MDC2359K/preprocessor.pkl"]
    protocol_path = inputs["_protocol"]

    # Load protocol to get target column and task info
    with open(protocol_path, "r") as f:
        protocol = json.load(f)
    task_info = protocol.get("task", {})
    outcome_cols = protocol.get("outcome_columns", [])
    if not outcome_cols:
        # fallback to brief specification
        outcome_cols = ["Class"]
    target_col = outcome_cols[0]
    excluded_cols = protocol.get("excluded_columns", [])

    # Load training data
    train_df = pd.read_parquet(train_path)

    # Remove excluded columns if any
    if excluded_cols:
        train_df = train_df.drop(columns=excluded_cols, errors='ignore')

    # Separate features and target
    y_train = train_df[target_col]
    X_train = train_df.drop(columns=[target_col])

    # Load the preprocessor fitted in the previous step
    with open(preprocessor_path, "rb") as f:
        preprocessor = pickle.load(f)

    # Transform training features, preserving index
    X_train_transformed = preprocessor.transform(X_train)
    if hasattr(X_train_transformed, "toarray"):  # handle sparse output
        X_train_transformed = X_train_transformed.toarray()
    X_train_transformed_df = pd.DataFrame(
        X_train_transformed, index=X_train.index
    )

    # Determine number of features to select
    n_features = X_train_transformed_df.shape[1]
    k = min(20, n_features)

    # Initialize SelectKBest with mutual information for classification
    selector = SelectKBest(score_func=mutual_info_classif, k=k)

    # Fit the selector on the training data using fit_record
    mlca_runtime.set_seed(0)
    mlca_runtime.fit_record(
        estimator_or_pipeline=selector,
        X=X_train_transformed_df,
        partition="train",
        y=y_train,
    )

    # Save the fitted selector as required output
    mlca_runtime.save_model(selector, "selector.pkl")

    # Minimal diagnostic output (≤5 lines)
    print(f"Train samples: {X_train.shape[0]}, original features: {X_train.shape[1]}")
    print(f"After preprocessing: {X_train_transformed_df.shape[1]} features")
    print(f"SelectKBest chosen k = {k}")

if __name__ == "__main__":
    main()
