import mlca_runtime
import pandas as pd
import cloudpickle
import json
from sklearn.feature_selection import SelectKBest, mutual_info_classif

def main():
    # Set seed for reproducibility
    mlca_runtime.set_seed(42)

    # Obtain input paths
    inputs = mlca_runtime.inputs()
    train_path = inputs["train"]
    val_path = inputs["val"]
    preproc_path = inputs["05_preprocess_fit_preprocessing_1B7Y9M5Z/preprocessor.pkl"]
    protocol_path = inputs["_protocol"]

    # Load data
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    # Load previously fitted preprocessor
    with open(preproc_path, "rb") as f:
        preprocessor = cloudpickle.load(f)

    # Transform features, preserving row index as DataFrame
    X_train = pd.DataFrame(preprocessor.transform(train_df), index=train_df.index)
    X_val = pd.DataFrame(preprocessor.transform(val_df), index=val_df.index)

    # Load protocol to get target column information
    with open(protocol_path, "r") as f:
        protocol = json.load(f)

    target_col = protocol["columns"]["target"]  # expected: 'heart_disease_binary'

    # Separate outcomes
    y_train = train_df[target_col]
    y_val = val_df[target_col]

    # Determine number of features and k for SelectKBest
    n_features = X_train.shape[1]
    k = min(20, n_features)

    # Initialize selector with mutual information scoring
    selector = SelectKBest(score_func=mutual_info_classif, k=k)

    # Fit selector on training data only, using fit_record
    mlca_runtime.fit_record(selector, X_train, partition='train', y=y_train)

    # Save the fitted selector model
    mlca_runtime.save_model(selector, "selector.pkl")

    # Brief diagnostic output (within allowed limits)
    print(f"Train shape: {train_df.shape}")
    print(f"Number of features: {n_features}")
    print(f"Selected k: {k}")

if __name__ == "__main__":
    main()
