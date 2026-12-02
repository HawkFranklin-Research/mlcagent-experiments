import mlca_runtime
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_curve,
)

def main():
    mlca_runtime.set_seed(42)
    inputs = mlca_runtime.inputs()
    _ = mlca_runtime.output_dir()  # not needed directly

    # Load validation data
    val_path = inputs["val"]
    df_val = pd.read_parquet(val_path)
    target_col = "Class"
    y_val = df_val[target_col].values
    X_val = df_val.drop(columns=[target_col])

    # Identify model pickle files
    model_map = {}
    for key, info in inputs.items():
        if isinstance(info, dict) and info.get("format") == ".pkl" and "model" in info["name"].lower():
            name = info["name"]
            if "logistic" in name:
                mname = "logistic"
            elif "alternative" in name:
                mname = "alternative"
            else:
                mname = name.replace(".pkl", "")
            model_map[mname] = info["name"]

    # Load models
    models = {}
    for mname, pkl_name in model_map.items():
        with open(inputs[pkl_name], "rb") as f:
            models[mname] = pickle.load(f)

    rows = []
    roc_auc_vals = {}

    for mname, model in models.items__":
        # Predict probabilities
        y_proba = model.predict_proba(X_val)
        classes = model.classes_
        # Binarize for Brier score
        y_bin = (y_val[:, None] == classes).astype(int)

        # ROC AUC (macro ovr)
        roc_auc = roc_auc_score(y_val, y_proba, multi_class="ovr", average="macro")
        # PR AUC (macro ovr)
        pr_auc = average_precision_score(y_val, y_proba, average="macro")
        # Balanced accuracy
        y_pred = model.predict(X_val)
        bal_acc = balanced_accuracy_score(y_val, y_pred)
        # Brier score
        brier = brier_score_loss(y_bin, y_proba)

        roc_auc_vals[mname] = roc_auc

        # Per-class Youden J threshold
        sens_list = []
        spec_list = []
        thr_list = []
        for idx, _ in enumerate(classes):
            y_true_bin = (y_val == classes[idx]).astype(int)
            y_score = y_proba[:, idx]
            fpr, tpr, thr = roc_curve(y_true_bin, y_score)
            youden = tpr - fpr
            best = np.argmax(youden)
            sens_list.append(tpr[best])
            spec_list.append(1 - fpr[best])
            thr_list.append(thr[best])
        sens_macro = float(np.mean(sens_list))
        spec_macro = float(np.mean(spec_list))
        thr_macro = float(np.mean(thr_list)) if thr_list else np.nan

        # Append metric rows
        for metric, value, thr in [
            ("roc_auc", roc_auc, np.nan),
            ("pr_auc", pr_auc, np.nan),
            ("balanced_accuracy", bal_acc, np.nan),
            ("brier", brier, np.nan),
            ("sensitivity", sens_macro, thr_macro),
            ("specificity", spec_macro, thr_macro),
        ]:
            rows.append({
                "model": mname,
                "metric": metric,
                "value": round(float(value), 6),
                "threshold": thr if not np.isnan(thr) else np.nan,
            })
            mlca_runtime.record_metric(
                name=f"{metric}_{mname}",
                value=float(value),
                split="val",
            )

    metrics_df = pd.DataFrame(rows)
    metrics_df = metrics_df[["model", "metric", "value", "threshold"]]
    mlca_runtime.save_table(
        metrics_df, name="validation_metrics.csv", caption="Validation metrics for candidate models"
    )

    # Best model by ROC AUC
    best_model = max(roc_auc_vals, key=roc_auc_vals.get)
    best_val_roc_auc = roc_auc_vals[best_model]

    mlca_runtime.record_fact_candidate(
        key="best_model",
        value=best_model,
        unit=None,
        source="validation_metrics.csv",
    )
    mlca_runtime.record_fact_candidate(
        key="best_val_roc_auc",
        value=best_val_roc_auc,
        unit=None,
        source="validation_metrics.csv",
    )

    print(f"Loaded {len(models)} models")
    print(f"Validation set shape: {X_val.shape}")
    print(f"Best model: {best_model} (ROC AUC = {best_val_roc_auc:.4f})")

if __name__ == "__main__":
    main()
