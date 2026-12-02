import mlca_runtime
import pandas as pd
import pickle
import json
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

def main():
    inputs = mlca_runtime.inputs()
    protocol = json.loads(inputs["_protocol"].read_text())
    target_col = protocol.get("task", {}).get("target", "income")
    excluded_columns = protocol.get("excluded_columns", [])
    # Load training and validation data
    train_df = pd.read_parquet(inputs["train"])
    val_df = pd.read_parquet(inputs["val"])
    # Separate features and target, also drop excluded columns
    drop_cols = [target_col] + excluded_columns
    X_train = train_df.drop(columns=drop_cols)
    y_train = train_df[target_col]
    X_val = val_df.drop(columns=drop_cols)
    y_val = val_df[target_col]
    # Load preprocessor and feature selector
    with open(inputs["05_preprocess_fit_preprocessing_8RC9967V/preprocessor.pkl"], "rb") as f:
        preprocessor = pickle.load(f)
    with open(inputs["07_features_select_features_XP5K3QZV/selector.pkl"], "rb") as f:
        selector = pickle.load(f)
    # Set seed for reproducibility
    seed = 42
    mlca_runtime.set_seed(seed)
    # Build the pipeline: preprocessing -> selection -> HistGradientBoostingClassifier
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("selector", selector),
        ("clf", HistGradientBoostingClassifier(random_state=seed))
    ])
    # Fit on training data only
    mlca_runtime.fit_record(pipeline, X_train, partition="train", y=y_train)
    # Evaluate on validation (threshold selection is validation‑only for binary)
    val_proba = pipeline.predict_proba(X_val)[:, 1]
    val_auc = roc_auc_score(y_val, val_proba)
    mlca_runtime.record_metric("roc_auc", val_auc, split="val")
    # Save the full pipeline as required output
    mlca_runtime.save_model(pipeline, "alternative_model.pkl")

if __name__ == "__main__":
    main()
