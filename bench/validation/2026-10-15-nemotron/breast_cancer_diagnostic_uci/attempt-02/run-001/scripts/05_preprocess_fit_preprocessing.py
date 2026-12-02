import mlca_runtime
import pandas as pd
import json
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def main():
    # Get input paths
    inputs = mlca_runtime.inputs()
    train_path = inputs["train"]
    val_path = inputs["val"]
    protocol_path = inputs["_protocol"]

    # Load data
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    # Load protocol JSON
    protocol_json = json.loads(protocol_path.read_text())

    # Brief as described in the problem statement
    brief = {
        "answers": {
            "aim": "Predict the recorded outcome using the declared features",
            "repeated_subjects": "no",
            "target": "Diagnosis",
            "unit": "One subject",
        },
        "columns": {"target": "Diagnosis"},
        "primary_data": "breast_cancer_diagnostic_uci",
        "task": {"type": "binary", "n_classes": 2, "primary_metric": "roc_auc"},
        "excluded_columns": [],
    }

    # Determine outcome column and excluded columns
    outcome_col = brief["columns"]["target"]
    excluded_cols = set(brief.get("excluded_columns", [])) | set(protocol_json.get("excluded_columns", []))
    excluded_cols.add(outcome_col)

    # Feature columns
    feature_cols = [c for c in train_df.columns if c not in excluded_cols]

    # Split features and target (target not used for preprocessing)
    X_train = train_df[feature_cols]
    X_val = val_df[feature_cols]

    # Identify numeric and categorical columns
    numeric_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()

    # Build transformers
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    # Fit on training data using fit_record
    fitted_preprocessor = mlca_runtime.fit_record(
        preprocessor, X_train, partition="train"
    )

    # Transform validation data (just to check)
    _ = fitted_preprocessor.transform(X_val)

    # Save the fitted preprocessor
    mlca_runtime.save_model(fitted_preprocessor, "preprocessor.pkl")

    # Brief output
    print(f"Train shape: {train_df.shape}")
    print(f"Val shape: {val_df.shape}")
    print(f"Features used: {len(feature_cols)}")

if __name__ == "__main__":
    main()
