import mlca_runtime
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

def main():
    # Set seed
    seed = 42
    mlca_runtime.set_seed(seed)

    # Obtain input paths
    inputs = mlca_runtime.inputs()
    train_path = inputs["train"]
    val_path = inputs["val"]
    preprocessor_path = inputs["05_preprocess_fit_preprocessing_RKZH24EE/preprocessor.pkl"]
    selector_path = inputs["06_features_select_features_10SX6SH7/selector.pkl"]

    # Load data
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    target_col = "heart_disease_binary"
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_val = val_df.drop(columns=[target_col])
    y_val = val_df[target_col]

    # Load fitted preprocessor and selector
    preprocessor = joblib.load(preprocessor_path)
    selector = joblib.load(selector_path)

    # Build pipeline
    clf = HistGradientBoostingClassifier(random_state=seed)
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("selector", selector),
        ("clf", clf)
    ])

    # Fit on training data using fit_record
    fitted_pipeline = mlca_runtime.fit_record(pipeline, X_train, partition="train", y=y_train)

    # Evaluate on validation set (no fitting)
    val_proba = fitted_pipeline.predict_proba(X_val)[:, 1]
    val_roc_auc = roc_auc_score(y_val, val_proba)
    mlca_runtime.record_metric(name="roc_auc", value=val_roc_auc, split="val")

    # Save the full pipeline
    mlca_runtime.save_model(fitted_pipeline, "alternative_model.pkl")
    # Optional short prints
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Validation ROC AUC: {val_roc_auc:.4f}")

if __name__ == "__main__":
    main()
