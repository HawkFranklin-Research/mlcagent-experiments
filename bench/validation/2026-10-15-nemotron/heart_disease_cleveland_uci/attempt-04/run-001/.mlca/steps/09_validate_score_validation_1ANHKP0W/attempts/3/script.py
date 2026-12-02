import mlca_runtime
import pandas as pd
import numpy as np
import pickle
import json
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve, balanced_accuracy_score

mlca_runtime.set_seed(42)

inputs = mlca_runtime.inputs()
protocol = json.loads(inputs["_protocol"].read_text())
target = "heart_disease_binary"
excluded = protocol.get("excluded_columns", [])

train_df = pd.read_parquet(inputs["train"])
val_df = pd.read_parquet(inputs["val"])

X_train = train_df.drop(columns=[target])
y_train = train_df[target]
X_val = val_df.drop(columns=[target])
y_val = val_df[target]

if excluded:
    X_train = X_train.drop(columns=excluded, errors="ignore")
    X_val = X_val.drop(columns=excluded, errors="ignore")

preprocessor = pickle.load(inputs["05_preprocess_fit_preprocessing_HQJKY8AR/preprocessor.pkl"].open("rb"))
selector = pickle.load(inputs["06_features_select_features_NQS5MBE4/selector.pkl"].open("rb"))
logistic_model = pickle.load(inputs["07_model_train_logistic_4BJSGSDG/model.pkl"].open("rb"))
alt_model = pickle.load(inputs["08_model_train_alternative_N7PXGERA/alternative_model.pkl"].open("rb"))

def predict_proba(model, X_df):
    # preprocessing
    X_pre = preprocessor.transform(X_df)
    try:
        feature_names = preprocessor.get_feature_names_out()
    except AttributeError:
        feature_names = None
    if feature_names is not None:
        X_pre = pd.DataFrame(X_pre, columns=feature_names, index=X_df.index)
    else:
        X_pre = pd.DataFrame(X_pre, index=X_df.index)
    # selection
    X_sel = selector.transform(X_pre)
    # model expects array-like
    return model.predict_proba(X_sel)[:, 1]

y_prob_log = predict_proba(logistic_model, X_val)
y_prob_alt = predict_proba(alt_model, X_val)

def compute_metrics(y_true, y_prob):
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    youden = tpr - fpr
    idx = np.argmax(youden)
    best_thr = thr[idx]
    sens = tpr[idx]
    spec = 1 - fpr[idx]
    bal_acc = balanced_accuracy_score(y_true, (y_prob >= best_thr).astype(int))
    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "balanced_accuracy": bal_acc,
        "threshold": best_thr
    }

m_log = compute_metrics(y_val, y_prob_log)
m_alt = compute_metrics(y_val, y_prob_alt)

rows = []
for name, met in [("logistic", m_log), ("alternative", m_alt)]:
    for metric in ["roc_auc", "pr_auc", "brier", "balanced_accuracy"]:
        val = met[metric]
        thr = met["threshold"] if metric == "balanced_accuracy" else np.nan
        rows.append({"model": name, "metric": metric, "value": val, "threshold": thr})

df = pd.DataFrame(rows)
df["value"] = df["value"].round(6)
out_path = mlca_runtime.save_table(df, "validation_metrics.csv", caption="Validation metrics for candidate models")

for model_name in ["logistic", "alternative"]:
    roc_val = df.loc[(df["model"] == model_name) & (df["metric"] == "roc_auc"), "value"].iloc[0]
    mlca_runtime.record_metric(name="roc_auc", value=float(roc_val), split="val")

roc_df = df[df["metric"] == "roc_auc"]
best_row = roc_df.loc[roc_df["value"].idxmax()]
best_model = best_row["model"]
best_val_roc_auc = float(best_row["value"])

mlca_runtime.record_fact_candidate(key="best_model", value=best_model, source="validation_metrics.csv")
mlca_runtime.record_fact_candidate(key="best_val_roc_auc", value=best_val_roc_auc, source="validation_metrics.csv")

print(f"Validation shapes: train {X_train.shape}, val {X_val.shape}")
print(f"Best model: {best_model} (val ROC AUC = {best_val_roc_auc:.4f})")
