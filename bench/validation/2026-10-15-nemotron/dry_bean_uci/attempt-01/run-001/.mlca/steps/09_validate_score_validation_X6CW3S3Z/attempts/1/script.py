import mlca_runtime
import pandas as pd
import numpy as np
import pickle
import json
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
)
from sklearn.preprocessing import label_binarize

def main():
    inputs = mlca_runtime.inputs()
    output_dir = mlca_runtime.output_dir()

    # Load validation data
    val_path = inputs["val"]
    df_val = pd.read_parquet(val_path)
    target_col = "Class"
    y_val = df_val[target_col].values
    X_val = df_val.drop(columns=[target_col])

    # Identify model pickle files
    model_paths = {}
    for key, info in inputs.items():
        if isinstance(info, dict) and info.get("format") == ".pkl" and "model" in info["name"].lower():
            # Use a readable name
            name = info["name"]
            if "logistic" in name:
                model_name = "logistic"
            elif "alternative" in name:
                model_name = "alternative"
            else:
                model_name = name.replace(".pkl", "")
            model_paths[model_name] = info["name"]

    # Load models
    models = {}
    for model_name, pickle_name in model_paths.items():
        path = inputs[pickle_name]
        with open(path, "rb") as f:
            models[model_name] = pickle.load(f)

    # Prepare results rows
    rows = []
    roc_auc_vals = {}

    for model_name, model in models.items():
        # Predict probabilities
        y_proba = model.predict_proba(X_val)
        # Ensure ordering matches model.classes_
        classes = model.classes_
        # Binarize true labels for Brier score
        y_bin = label_binarize(y_val, classes=classes)

        # ROC AUC (macro ovr)
        roc_auc = roc_auc_score(y_val, y_proba, multi_class="ovr", average="macro")
        # PR AUC (macro ovr)
        pr_auc = average_precision_score(y_val, y_proba, average="macro")
        # Balanced accuracy
        y_pred = model.predict(X_val)
        bal_acc = balanced_accuracy_score(y_val, y_pred)
        # Brier score
        brier = brier_score_loss(y_bin, y_proba)

        roc_auc_vals[model_name] = roc_auc

        # Append rows (threshold not applicable for multiclass -> NaN)
        for metric_name, value in [
            ("roc_auc", roc_auc),
            ("pr_auc", pr_auc),
            ("balanced_accuracy", bal_acc),
            ("brier", brier),
        ]:
            rows.append(
                {
                    "model": model_name,
                    "metric": metric_name,
                    "value": round(float(value), 6),
                    "threshold": np.nan,
                }
            )

            # Record metric per model
            mlca_runtime.record_metric(
                name=f"{metric_name}_{model_name}",
                value=float(value),
                split="val",
            )

    # Build dataframe and save
    metrics_df = pd.DataFrame(rows)
    # Order columns as required
    metrics_df = metrics_df[["model", "metric", "value", "threshold"]]
    output_path = mlca_runtime.save_table(
        metrics_df, name="validation_metrics.csv", caption="Validation metrics for candidate models"
    )

    # Determine best model based on ROC AUC
    best_model_name = max(roc_auc_vals, key=roc_auc_vals.get)
    best_val_roc_auc = roc_auc_vals[best_model_name]

    # Record facts
    mlca_runtime.record_fact_candidate(
        key="best_model",
        value=best_model_name,
        unit=None,
        source="validation_metrics.csv",
    )
    mlca_runtime.record_fact_candidate(
        key="best_val_roc_auc",
        value=best_val_roc_auc,
        unit=None,
        source="validation_metrics.csv",
    )

    # Minimal output
    print(f"Loaded {len(models)} models")
    print(f"Validation set shape: {X_val.shape}")
    print(f"Best model: {best_model_name} (ROC AUC = {best_val_roc_auc:.4f})")


if __name__ == "__main__":
    main()
