import mlca_runtime
import pandas as pd
import numpy as np
import pickle
import json
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve

def main():
    mlca_runtime.set_seed(42)

    inputs = mlca_runtime.inputs()
    train_path = inputs["train"]
    val_path = inputs["val"]
    preprocessor_path = inputs["05_preprocess_fit_preprocessing_S2C0AZAN/preprocessor.pkl"]
    selector_path = inputs["06_features_select_features_WQ5SQMKZ/selector.pkl"]
    logistic_model_path = inputs["07_model_train_logistic_4TYVGV4W/model.pkl"]
    alt_model_path = inputs["08_model_train_alternative_J774JVVM/alternative_model.pkl"]
    protocol_path = inputs["_protocol"]

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    protocol = json.loads(protocol_path.read_text())
    outcome_col = protocol.get("output", {}).get("columns", {}).get("target")
    if outcome_col is None:
        outcome_col = "Diagnosis"
    excluded = protocol.get("excluded_columns", [])
    feature_cols = [c for c in train_df.columns if c not in excluded and c != outcome_col]

    with open(preprocessor_path, "rb") as f:
        preprocessor = pickle.load(f)
    with open(selector_path, "rb") as f:
        selector = pickle.load(f)

    X_val_raw = val_df[feature_cols]
    X_val_pre = preprocessor.transform(X_val_raw)
    X_val_sel = selector.transform(X_val_pre)

    with open(logistic_model_path, "rb") as f:
        logistic_model = pickle.load(f)
    with open(alt_model_path, "rb") as f:
        alt_model = pickle.load(f)

    models = {"logistic": logistic_model, "alternative": alt_model}
    y_val = val_df[outcome_col].values

    records = []
    roc_auc_vals = {}

    for name, model in models.items():
        try:
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_val_sel)
                if probs.shape[1] < 2:
                    raise ValueError("predict_proba returned less than 2 columns")
                y_prob = probs[:, 1]
            else:
                raise AttributeError("No predict_proba")
        except (AttributeError, ValueError):
            if hasattr(model, "decision_function"):
                from scipy.special import expit
                y_prob = expit(model.decision_function(X_val_sel))
            else:
                raise RuntimeError(f"Model {name} lacks predict_proba and decision_function")

        roc_auc = roc_auc_score(y_val, y_prob)
        pr_auc = average_precision_score(y_val, y_prob)
        brier = brier_score_loss(y_val, y_prob)

        fpr, tpr, thresholds = roc_curve(y_val, y_prob)
        youden_j = tpr - fpr
        best_idx = np.argmax(youden_j)
        best_thresh = thresholds[best_idx]
        sensitivity = tpr[best_idx]
        specificity = 1 - fpr[best_idx]
        balanced_acc = (sensitivity + specificity) / 2.0

        roc_auc_vals[name] = roc_auc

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

        mlca_runtime.record_metric(name="roc_auc", value=float(roc_auc), split="val")

    output_dir = mlca_runtime.output_dir()
    metrics_df = pd.DataFrame(records)
    mlca_runtime.save_table(metrics_df, name="validation_metrics.csv")

    best_model_name = max(roc_auc_vals, key=roc_auc_vals.get)
    best_val_roc_auc = roc_auc_vals[best_model_name]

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

    print(f"Saved validation metrics for {len(models)} models.")
    print(f"Best model: {best_model_name} (ROC AUC = {best_val_roc_auc:.4f})")

if __name__ == "__main__":
    main()
