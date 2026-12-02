import mlca_runtime
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import json

def main():
    mlca_runtime.set_seed(42)
    inputs = mlca_runtime.inputs()

    # Load protocol to get target column
    protocol_path = inputs["_protocol"]
    with open(protocol_path) as f:
        protocol = json.load(f)
    target_col = protocol["columns"]["target"]  # heart_disease_binary

    # Load data
    train_df = pd.read_parquet(inputs["train"])
    val_df = pd.read_parquet(inputs["val"])

    # Separate features and target
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_val = val_df.drop(columns=[target_col])
    y_val = val_df[target_col]

    # Load preprocessing and selector artifacts
    preprocessor = joblib.load(inputs["05_preprocess_fit_preprocessing_RFXK6WNH/preprocessor.pkl"])
    selector = joblib.load(inputs["06_features_select_features_JNET0W3F/selector.pkl"])

    # Build pipeline: preprocessing -> selector -> logistic regression
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("selector", selector),
        ("clf", LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000))
    ])

    # Fit on training data using fit_record
    mlca_runtime.fit_record(pipeline, X_train, partition='train', y=y_train)

    # Evaluate on validation (no fitting)
    val_proba = pipeline.predict_proba(X_val)[:, 1]
    val_auc = roc_auc_score(y_val, val_proba)
    mlca_runtime.record_metric(name="roc_auc", value=val_auc, split="val")

    # Save the full pipeline
    mlca_runtime.save_model(pipeline, "model.pkl")

    # Brief diagnostic output
    print(f"Train shape: {X_train.shape}")
    print(f"Val shape: {X_val.shape}")
    print(f"Validation ROC AUC: {val_auc:.4f}")

if __name__ == "__main__":
    main()
