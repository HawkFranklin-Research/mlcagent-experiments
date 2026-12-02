import mlca_runtime
import pandas as pd
import pickle
import json
from sklearn.feature_selection import SelectKBest, mutual_info_classif

def main():
    # Obtain input paths
    inputs = mlca_runtime.inputs()
    train_path = inputs["train"]
    val_path = inputs["val"]
    preprocessor_path = inputs["05_preprocess_fit_preprocessing_S2C0AZAN/preprocessor.pkl"]
    protocol_path = inputs["_protocol"]

    # Load data
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    # Load protocol to confirm task details (target column is known from brief)
    with open(protocol_path, "r") as f:
        protocol = json.load(f)
    target_col = "Diagnosis"  # as given in brief and protocol

    # Separate features and target
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_val = val_df.drop(columns=[target_col])
    y_val = val_df[target_col]  # not used for fitting

    # Load preprocessor fitted on training data
    with open(preprocessor_path, "rb") as f:
        preprocessor = pickle.load(f)

    # Transform features (preserve index)
    def transform_to_df(X):
        arr = preprocessor.transform(X)
        if isinstance(arr, pd.DataFrame):
            return arr
        # Try to get feature names from preprocessor
        if hasattr(preprocessor, "get_feature_names_out"):
            try:
                names = preprocessor.get_feature_names_out()
            except Exception:
                names = [f"f{i}" for i in range(arr.shape[1])]
        else:
            names = [f"f{i}" for i in range(arr.shape[1])]
        return pd.DataFrame(arr, index=X.index, columns=names)

    X_train_trans = transform_to_df(X_train)
    X_val_trans = transform_to_df(X_val)

    # Determine number of features to select
    n_features = X_train_trans.shape[1]
    k = min(20, n_features)

    # Initialize selector
    selector = SelectKBest(score_func=mutual_info_classif, k=k)

    # Fit selector on training data using fit_record
    selector_fitted = mlca_runtime.fit_record(
        selector,
        X_train_trans,
        partition="train",
        y=y_train
    )

    # Save the fitted selector
    mlca_runtime.save_model(selector_fitted, "selector.pkl")

    # Brief diagnostic output (≤5 lines)
    print(f"Train features shape: {X_train_trans.shape}")
    print(f"Selected k: {k}")
    print(f"Number of selected features: {selector_fitted.get_support().sum()}")

if __name__ == "__main__":
    main()
