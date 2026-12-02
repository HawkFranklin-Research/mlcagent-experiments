import mlca_runtime
import pandas as pd
import numpy as np
import json
import pickle
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve

def main():
    inputs = mlca_runtime.inputs()
    # mlca_runtime.output_dir()  # available if needed
    mlca_runtime.set_seed(42)

    # ----- load protocol -----
    protocol_raw = inputs()["_protocol"].read_text()
    protocol = json.loads(protocol_raw)
    excluded_cols = protocol.get("excluded_columns", [])
    target_col = "Diagnosis"  # from brief

    # ----- load data -----
    train_df = pd.read_parquet(inputs()["train"])
    val_df = pd.read_parquet(inputs()["val"])

    def get_X_y(df):
        drop_cols = [target_col] + [c for c in excluded_cols if c in df.columns]
        X = df.drop(columns=drop_cols, errors="ignore")
        y = df[target_col] if target_col in df.columns else None
        return X, y

    X_train, y_train = get_X_y(train_df)
    X_val, y_val = get_X_y(val_df)

    # ----- load preprocessing objects -----
    with open(inputs()["05_preprocess_fit_preprocessing_RZYDA86N/preprocessor.pkl"], "rb") as f:
        preprocessor = pickle.load(f)
    with open(inputs()["06_features_select_features_V7PD32JZ/selector.pkl"], "rb") as f:
        selector = pickle.load(f)

    # transform
    X_train_proc = preprocessor.transform(X_train)
    X_val_proc = preprocessor.transform(X_val)

    X_train_sel = selector.transform(X_train_proc)
    X_val_sel = selector.transform(X_val_proc)

    # feature names (fallback to generic)
    try:
        feature_names = selector.get_feature_names_out()
    except AttributeError:
        feature_names = [f"f{i}" for i in range(X_train_sel.shape[1])]

    X_train_sel_df = pd.DataFrame(X_train_sel, index=X_train.index, columns=feature_names)
    X_val_sel_df = pd.DataFrame(X_val_sel, index=X_val.index, columns=feature_names)

    # ----- load models -----
    with open(inputs()["07_model_train_logistic_YEXJ0W9J/model.pkl"], "rb") as f:
        model_logistic = pickle.load(f)
    with open(inputs()["08_model_train_alternative_46NGSJY7/alternative_model.pkl"], "rb") as f:
        model_alt = pickle.load(f)

    models = {
        "logistic": model_logistic,
        "alternative": model_alt
    }

    rows = []
    best_roc_auc = -np.inf
    best_model_name = None

    for name, model in models.items():
        # predict probabilities for positive class
        if hasattr(model, "classes_"):
            classes = model.classes_
            if 1 in classes:
                pos_idx = list(classes).index(1)
            else:
                pos_idx = 1  # fallback
        else:
            pos_idx = 1
        prob_val = model.predict_proba(X_val_sel_df)[:, pos_idx]

        # metrics
        roc_auc = roc_auc_score(y_val, prob_val)
        pr_auc = average_precision_score(y_val, prob_val)
        brier = brier_score_loss(y_val, prob_val)

        # Youden threshold
        fpr, tpr, thresholds = roc_curve(y_val, prob_val)
        j_scores = tpr - fpr
        best_idx = np.argmax(j_scores)
        best_thresh = thresholds[best_idx]
        sens = tpr[best_idx]
        spec = 1 - fpr[best_idx]
        bal_acc = (sens + spec) / 2.0

        # record rows
        rows.append({"model": name, "metric": "roc_auc", "value": roc_auc, "threshold": best_thresh})
        rows.append({"model": name, "metric": "pr_auc", "value": pr_auc, "threshold": best_thresh})
        rows.append({"model": name, "metric": "balanced_accuracy", "value": bal_acc, "threshold": best_thresh})
        rows.append({"model": name, "metric": "brier_score", "value": brier, "threshold": best_thresh})

        # record roc_auc metric
        mlca_runtime.record_metric(name="roc_auc", value=roc_auc, split="val")

        # track best model
        if roc_auc > best_roc_auc:
            best_roc_auc = roc_auc
            best_model_name = name

    # ----- save validation metrics -----
    metrics_df = pd.DataFrame(rows)
    metrics_df["value"] = metrics_df["value"].round(4)
    metrics_df["threshold"] = metrics_df["threshold"].round(4)
    mlca_runtime.save_table(metrics_df, "validation_metrics.csv")

    # ----- record facts -----
    mlca_runtime.record_fact_candidate(key="best_model", value=best_model_name,
                                       source="validation_metrics.csv")
    mlca_runtime.record_fact_candidate(key="best_val_roc_auc", value=best_roc_auc,
                                       source="validation_metrics.csv")

    # ----- brief output -----
    print(f"Train shape: {train_df.shape}")
    print(f"Val shape: {val_df.shape}")
    print(f"Best model: {best_model_name} (ROC AUC = {best_roc_auc:.4f})")

if __name__ == "__main__":
    main()
