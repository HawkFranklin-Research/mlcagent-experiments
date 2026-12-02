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
    # Load data
    train_df = pd.read_parquet(inputs["train"])
    val_df = pd.read_parquet(inputs["val"])
    # Determine columns to drop, only if present to avoid KeyError
    drop_cols = [c for c in ([target_col] + excluded_columns) if c in train_df.columns]
    X_train = train_df.drop(columns=drop_cols)
    y_train = train_df[target_col]
    drop_cols_val = [c for c in ([target_col] + excluded_columns) if c in val_df.columns]
    X_val = val_df.drop(columns=drop_cols_val)
    y_val = val_df[target_col]
    # Load preprocessor and selector
    with open(inputs["05_preprocess_fit_preprocessing_8RC9967V/preprocessor.pkl"], "rb") as f:
        preprocessor = pickle.load(f)
    with open(inputs["07_features_select_features_XP5K3QZV/selector.pkl"], "rb") as f:
        selector = pickle.load(f)
    # Set seed
    seed = 42
    mlca_runtime.set_seed(seed)
    # Build pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("selector", selector),
        ("clf", HistGradientBoostingClassifier(random_state=seed))
    ])
    # Fit on training data only
    mlca_runtime.fit_record(pipeline, X_train, partition="train", y=y_train)
    # Validation evaluation (binary threshold selection validation-only)
    val_proba = pipeline.predict_proba(X_val)[:, 1]
    val_auc = roc_auc_score(y_val, val_proba)
    mlca_runtime.record_metric("roc_auc", val_auc, split="val")
    # Save required output
    mlca_runtime.save_model(pipeline, "alternative_model.pkl")

if __name__ == "__main__":
    main()
