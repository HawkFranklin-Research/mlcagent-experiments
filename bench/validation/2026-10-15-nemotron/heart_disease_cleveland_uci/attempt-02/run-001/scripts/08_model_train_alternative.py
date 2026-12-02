import mlca_runtime
import pandas as pd
import pickle
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier

def main():
    inputs = mlca_runtime.inputs()
    # Load the declared _protocol (as required)
    import json
    with open(inputs['_protocol'], 'r') as f:
        protocol = json.load(f)
    # Outcome column from brief and _protocol
    target_col = "heart_disease_binary"
    # Load train and validation data
    train_df = pd.read_parquet(inputs['train'])
    val_df = pd.read_parquet(inputs['val'])
    # Separate features and target
    y_train = train_df[target_col]
    X_train = train_df.drop(columns=[target_col])
    y_val = val_df[target_col]
    X_val = val_df.drop(columns=[target_col])
    # Load preprocessor and feature selector
    with open(inputs['05_preprocess_fit_preprocessing_ZM767JFV/preprocessor.pkl'], 'rb') as f:
        preprocessor = pickle.load(f)
    with open(inputs['06_features_select_features_E7SF4FE3/selector.pkl'], 'rb') as f:
        selector = pickle.load(f)
    # Set seed for reproducibility
    seed = 42
    mlca_runtime.set_seed(seed)
    # HistGradientBoostingClassifier with default parameters besides random_state
    clf = HistGradientBoostingClassifier(random_state=seed)
    # Assemble full pipeline: preprocessing → selection → model
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('selector', selector),
        ('clf', clf)
    ])
    # Fit only on training data via fit_record
    fitted_pipeline = mlca_runtime.fit_record(pipeline, X_train, partition='train', y=y_train)
    # Save the complete pipeline as required output
    mlca_runtime.save_model(fitted_pipeline, "alternative_model.pkl")
    # Brief diagnostic output (within limits)
    print(f"Train samples: {X_train.shape[0]}, features: {X_train.shape[1]}")
    print(f"Val samples:   {X_val.shape[0]}, features: {X_val.shape[1]}")

if __name__ == "__main__":
    main()
