import mlca_runtime
import pandas as pd
import numpy as np
import pickle
import json
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve

def main():
    # Set seed for reproducibility
    mlca_runtime.set_seed(42)

    # Obtain input paths
    inputs = mlca_runtime.inputs()
    train_path = inputs["train"]
    val_path = inputs["val"]
    preprocessor_path = inputs["05_preprocess_fit_preprocessing_S2C0AZAN/preprocessor.pkl"]
    selector_path = inputs["06_features_select_features_WQ5SQMKZ/selector.pkl"]
    logistic_model_path = inputs["07_model_train_logistic_4TYVGV4W/model.pkl"]
    alt_model_path = inputs["08_model_train_alternative_J774JVVM/alternative_model.pkl"]
    protocol_path = inputs["_protocol"]

    # Load data
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    # Load protocol to confirm outcome column
    protocol = json.loads(protocol_path.read_text())
    outcome_col = protocol.get("output", {}).get("columns", {}).get("target", "Diagnosis")
    # Fallback to brief specification
    if outcome_col is None:
        outcome_col = "Diagnosis"

    # Determine feature columns (exclude outcome and any excluded columns)
    excluded = protocol.get("excluded_columns", [])
    feature_cols = [c for c in train_df.columns if c not in excluded and c != outcome_col]

    # Load preprocessing objects
    with open(preprocessor_path, "rb") as f:
        preprocessor = pickle.load(f)
    with open(selector_path, "rb") as f:
        selector = pickle.load(f)

    # Transform validation features
    X_val_raw = val_df[feature_cols]
    X_val_pre = preprocessor.transform(X_val_raw)
    X_val_sel = selector.transform(X_val_pre)

    # Load models
    with open(logistic_model_path, "rb") as f:
        logistic_model = pickle.load(f)
    with open(alt_model_path, "rb") as f:
        alt_model = pickle.load(f)

    models = {
        "logistic": logistic_model,
        "alternative": alt_model
    }

    y_val = val_df[outcome_col].values

    records = []
    roc_auc_vals = {}

    for name, model in models.items():
        # Predict probabilities for positive class
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_val_sel)[:, 1]
        else:
            # Fallback to decision function if needed
            y_prob = model.decision_function(X_val_sel)
            # Convert to probabilities via sigmoid (not ideal but for completeness)
            from scipy.special import expit
            y_prob = expit(y_prob)

        # Compute metrics
        roc_auc = roc_auc_score(y_val, y_prob)
        pr_auc = average_precision_score(y_val, y_prob)
        brier = brier_score_loss(y_val, y_prob)

        # Determine optimal threshold via Youden J
        fpr, tpr, thresholds = roc_curve(y_val, y_prob)
        youden_j = tpr - fpr
        best_idx = np.argmax(youden_j)
        best_thresh = thresholds[best_idx]
        sensitivity = tpr[best_idx]
        specificity = 1 - fpr[best_idx]
        balanced_acc = (sensitivity + specificity) / 2.0

        # Store ROC AUC for fact recording
        roc_auc_vals[name] = roc_auc

        # Append rows for each metric
        for metric_name, value in [
            ("roc_auc", roc_auc),
            ("pr_auc", pr_auc),
            ("balanced_accuracy", balanced_acc),
            ("brier", brier)
        ]:
            records.append({
                "model": name,
                "metric": metric_name,
                "value": round(float(value), 6),
                "threshold": round(float(best_thresh), 6)
            })

        # Record ROC AUC metric via runtime
        mlca_runtime.record_metric(name="roc_auc", value=float(roc_auc), split="val")

    # Create and save validation metrics table
    metrics_df = pd.DataFrame(records)
    output_dir = mlca_runtime.output_dir()
    metrics_path = output_dir / "validation_metrics.csv"
    mlca_runtime.save_table(metrics_df, name="validation_metrics.csv")

    # Determine best model based on validation ROC AUC
    best_model_name = max(roc_auc_vals, key=roc_auc_vals.get)
    best_val_roc_auc = roc_auc_vals[best_model_name]

    # Record facts
    mlca_runtime.record_fact_candidate(
        key="best_model",
        value=best_model_name,
        source="validation_metrics.csv"
    )
    mlca_runtime.record_fact_candidate(
        key="best_val_roc_auc",
        value=best_val_roc_auc,
        source="validation_metrics.csv"
    )

    # Optional: print minimal info
    print(f"Saved validation metrics for {len(models)} models.")
    print(f"Best model: {best_model_name} (ROC AUC = {best_val_roc_auc:.4f})")

if __name__ == "__main__":
    main()
