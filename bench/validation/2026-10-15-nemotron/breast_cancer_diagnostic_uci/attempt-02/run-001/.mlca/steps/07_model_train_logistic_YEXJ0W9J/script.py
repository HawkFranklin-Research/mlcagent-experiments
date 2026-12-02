import mlca_runtime
import pandas as pd
import pickle
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

def main():
    mlca_runtime.set_seed(42)
    inputs = mlca_runtime.inputs()

    # Load data
    train_df = pd.read_parquet(inputs['train'])
    val_df = pd.read_parquet(inputs['val'])

    # Load preprocessor and selector
    with open(inputs['05_preprocess_fit_preprocessing_RZYDA86N/preprocessor.pkl'], 'rb') as f:
        preprocessor = pickle.load(f)
    with open(inputs['06_features_select_features_V7PD32JZ/selector.pkl'], 'rb') as f:
        selector = pickle.load(f)

    # Brief (as provided in the prompt)
    brief = {
        "answers": {"aim": "Predict the recorded outcome using the declared features",
                    "repeated_subjects": "no",
                    "target": "Diagnosis",
                    "unit": "One subject"},
        "columns": {"target": "Diagnosis"},
        "primary_data": "breast_cancer_diagnostic_uci",
        "task": {"type": "binary", "n_classes": 2, "primary_metric": "roc_auc"},
        "excluded_columns": []
    }
    target_col = brief["columns"]["target"]

    # Split features and target
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_val = val_df.drop(columns=[target_col])
    y_val = val_df[target_col]

    # Model
    logreg = LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000, random_state=42)
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('selector', selector),
        ('clf', logreg)
    ])

    # Fit on training data only
    mlca_runtime.fit_record(pipeline, X_train, partition='train', y=y_train)

    # Validation evaluation (ROC AUC)
    val_probs = pipeline.predict_proba(X_val)[:, 1]
    val_auc = roc_auc_score(y_val, val_probs)
    mlca_runtime.record_metric(name='roc_auc', value=val_auc, split='val')

    # Save the full pipeline
    mlca_runtime.save_model(pipeline, "model.pkl")

    # Brief console output (limited to a few lines)
    print(f"Train shape: {train_df.shape}")
    print(f"Val shape: {val_df.shape}")
    print(f"Validation ROC AUC: {val_auc:.4f}")

if __name__ == "__main__":
    main()
