import mlca_runtime
import pandas as pd
import numpy as np
import joblib
import json
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, balanced_accuracy_score, roc_curve

def main():
    # Set seed for reproducibility
    mlca_runtime.set_seed(0)

    # Get input paths
    inputs = mlca_runtime.inputs()

    # Load protocol to get task details
    with open(inputs['_protocol']) as f:
        protocol = json.load(f)

    task = protocol.get('task', {})
    task_type = task.get('type', 'binary')
    primary_metric = task.get('primary_metric', 'roc_auc')
    outcome_cols = protocol.get('columns', {}).get('target', [])
    if isinstance(outcome_cols, str):
        outcome_cols = [outcome_cols]
    elif not isinstance(outcome_cols, list):
        outcome_cols = []
    excluded = protocol.get('excluded_columns', [])

    # Determine target column
    target_col = outcome_cols[0] if outcome_cols else 'heart_disease_binary'

    # Load data
    train_df = pd.read_parquet(inputs['train'])
    val_df = pd.read_parquet(inputs['val'])

    # Features (exclude target and any excluded columns)
    feature_cols = [c for c in train_df.columns if c not in excluded + [target_col]]
    X_train = train_df[feature_cols].copy()
    y_train = train_df[target_col].copy()
    X_val = val_df[feature_cols].copy()
    y_val = val_df[target_col].copy()

    # Load preprocessing artifacts
    preprocessor = joblib.load(inputs['05_preprocess_fit_preprocessing_RKZH24EE/preprocessor.pkl'])
    selector = joblib.load(inputs['06_features_select_features_10SX6SH7/selector.pkl'])

    # Transform
    X_train_proc = preprocessor.transform(X_train)
    X_val_proc = preprocessor.transform(X_val)
    X_train_sel = selector.transform(X_train_proc)
    X_val_sel = selector.transform(X_val_proc)

    # Get feature names after selection
    try:
        feature_names = selector.get_feature_names_out()
    except Exception:
        feature_names = [f'f{i}' for i in range(X_train_sel.shape[1])]

    X_train_sel_df = pd.DataFrame(X_train_sel, index=X_train.index, columns=feature_names)
    X_val_sel_df = pd.DataFrame(X_val_sel, index=X_val.index, columns=feature_names)

    # Load candidate models
    model_logistic = joblib.load(inputs['07_model_train_logistic_XSNPZ13E/model.pkl'])
    model_alternative = joblib.load(inputs['08_model_train_alternative_91DRDY61/alternative_model.pkl'])
    models = {
        'logistic': model_logistic,
        'alternative': model_alternative
    }

    records = []
    best_roc_auc = -np.inf
    best_model_name = None

    for name, model in models.items():
        # Predict probabilities on validation data
        prob = model.predict_proba(X_val_sel_df)[:, 1]

        # Compute metrics
        roc_auc = roc_auc_score(y_val, prob)
        pr_auc = average_precision_score(y_val, prob)
        brier = brier_score_loss(y_val, prob)

        # Youden J threshold
        fpr, tpr, thresholds = roc_curve(y_val, prob)
        youden = tpr - fpr
        best_idx = np.argmax(youden)
        threshold = thresholds[best_idx]
        sensitivity = tpr[best_idx]
        specificity = 1 - fpr[best_idx]

        # Balanced accuracy at Youden threshold
        y_pred = (prob >= threshold).astype(int)
        bal_acc = balanced_accuracy_score(y_val, y_pred)

        # Record each metric
        for metric_name, value in [
            ('roc_auc', roc_auc),
            ('pr_auc', pr_auc),
            ('balanced_accuracy', bal_acc),
            ('brier', brier)
        ]:
            records.append({
                'model': name,
                'metric': metric_name,
                'value': round(value, 6),
                'threshold': round(threshold, 6)
            })

        # Record ROC AUC per model
        mlca_runtime.record_metric(name=f'roc_auc_{name}', value=roc_auc, split='val')

        # Track best model
        if roc_auc > best_roc_auc:
            best_roc_auc = roc_auc
            best_model_name = name

    # Save validation metrics table
    metrics_df = pd.DataFrame(records)
    mlca_runtime.save_table(metrics_df, "validation_metrics.csv")

    # Record facts
    mlca_runtime.record_fact_candidate(key='best_model', value=best_model_name, source='validation_metrics.csv')
    mlca_runtime.record_fact_candidate(key='best_val_roc_auc', value=best_roc_auc, source='validation_metrics.csv')

    # Brief diagnostics (max 5 lines)
    print(f"Validation samples: {X_val_sel_df.shape[0]}")
    print(f"Best model: {best_model_name} (val ROC AUC = {best_roc_auc:.4f})")

if __name__ == "__main__":
    main()
