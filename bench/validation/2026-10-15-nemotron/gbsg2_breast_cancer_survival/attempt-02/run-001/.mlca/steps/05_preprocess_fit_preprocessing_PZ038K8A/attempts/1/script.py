import mlca_runtime
import pandas as pd
import json
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import numpy as np

def main():
    # Retrieve input paths
    inputs = mlca_runtime.inputs()
    train_path = inputs['train']
    val_path = inputs['val']
    protocol_path = inputs['_protocol']

    # Load data
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    # Load protocol (not strictly needed for preprocessing but read as required)
    _ = json.loads(protocol_path.read_text())

    # Outcome columns from the provided brief
    brief_json = {
        "answers": {"aim": "Predict the recorded outcome using the declared features",
                    "duration": "time", "event_column": "cens",
                    "repeated_subjects": "no", "target": "time",
                    "unit": "One subject"},
        "columns": {"duration": "time", "event_column": "cens", "target": "time"},
        "primary_data": "gbsg2_breast_cancer_survival",
        "task": {"type": "survival", "n_classes": None, "primary_metric": "c_index"},
        "excluded_columns": []
    }
    duration_col = brief_json["columns"]["duration"]
    event_col = brief_json["columns"]["event_column"]
    outcome_cols = [duration_col, event_col]

    # Features: exclude outcome columns
    feature_cols = [c for c in train_df.columns if c not in outcome_cols]
    X_train = train_df[feature_cols]
    X_val = val_df[feature_cols]

    # Identify numeric and categorical columns
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

    # Build transformers
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ],
        remainder='drop'
    )

    # Fit on training data
    mlca_runtime.fit_record(preprocessor, X_train, partition='train')

    # Transform validation data (just to verify)
    X_val_transformed = preprocessor.transform(X_val)
    print(f"Training features shape: {X_train.shape}")
    print(f"Validation transformed shape: {X_val_transformed.shape}")

    # Save the fitted preprocessor
    mlca_runtime.save_model(preprocessor, "preprocessor.pkl")

if __name__ == "__main__":
    main()
