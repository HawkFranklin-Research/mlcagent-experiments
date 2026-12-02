import mlca_runtime
import json
import pickle
import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif

def main():
    # Set seed for reproducibility
    mlca_runtime.set_seed(42)

    # Obtain input paths
    inputs = mlca_runtime.inputs()
    train_path = inputs["train"]
    preprocessor_path = inputs["05_preprocess_fit_preprocessing_HQJKY8AR/preprocessor.pkl"]
    manifest_path = inputs["05_preprocess_fit_preprocessing_HQJKY8AR/manifest.json"]
    protocol_path = inputs["_protocol"]

    # Load data
    train_df = pd.read_parquet(train_path)
    preprocessor = pickle.load(open(preprocessor_path, "rb"))
    manifest = json.loads(manifest_path.read_text())
    protocol = json.loads(protocol_path.read_text())

    # Determine target column from brief (provided in the prompt)
    target_col = "heart_disease_binary"

    # Separate features and target
    y_train = train_df[target_col]
    X_raw = train_df.drop(columns=[target_col])

    # Apply preprocessing
    X_processed = preprocessor.transform(X_raw)

    # Try to get feature names from manifest; fallback to generic names
    feature_names = manifest.get("features") if isinstance(manifest, dict) else None
    if not feature_names:
        # If manifest is a list, treat it as feature names
        if isinstance(manifest, list):
            feature_names = manifest
        else:
            feature_names = [f"f{i}" for i in range(X_processed.shape[1])]

    X_train = pd.DataFrame(
        X_processed, index=X_raw.index, columns=feature_names
    )

    # Determine k for SelectKBest
    n_features = X_train.shape[1]
    k = min(20, n_features)

    # Initialize selector
    selector = SelectKBest(score_func=mutual_info_classif, k=k)

    # Fit selector on training data using fit_record
    mlca_runtime.fit_record(
        selector,
        X_train,
        partition="train",
        y=y_train,
    )

    # Save the selector model
    mlca_runtime.save_model(selector, "selector.pkl")

    # Optional: print brief info (counts/shapes)
    print(f"Train shape: {train_df.shape}")
    print(f"Features after preprocessing: {X_train.shape[1]}")
    print(f"Selected k: {k}")

if __name__ == "__main__":
    main()
