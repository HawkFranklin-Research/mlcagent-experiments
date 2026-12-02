import mlca_runtime
import pandas as pd
import json
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def main():
    # Obtain input paths
    inputs = mlca_runtime.inputs()
    train_path = inputs["train"]
    val_path = inputs["val"]
    protocol_path = inputs["_protocol"]
    
    # Load data
    train = pd.read_parquet(train_path)
    val = pd.read_parquet(val_path)
    protocol_json = json.loads(protocol_path.read_text())
    
    # Brief provided in the prompt
    brief = {
        "answers": {
            "aim": "Predict the recorded outcome using the declared features",
            "duration": "time",
            "event_column": "status",
            "repeated_subjects": "no",
            "target": "time",
            "unit": "One subject"
        },
        "columns": {"duration": "time", "event_column": "status", "target": "time"},
        "primary_data": "lung_cancer_survival",
        "task": {"type": "survival", "n_classes": None, "primary_metric": "c_index"},
        "excluded_columns": []
    }
    
    # Determine outcome columns to exclude
    duration_col = brief["columns"]["duration"]
    event_col = brief["columns"]["event_column"]
    target_col = brief["columns"]["target"]
    outcome_cols = {duration_col, event_col, target_col}
    outcome_cols.update(protocol_json.get("excluded_columns", []))
    
    # Feature columns are all others
    feature_cols = [c for c in train.columns if c not in outcome_cols]
    
    # Separate numeric and categorical features
    numeric_cols = train[feature_cols].select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = train[feature_cols].select_dtypes(include=["object", "category"]).columns.tolist()
    
    # Build preprocessing pipeline
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols)
        ],
        remainder="drop"
    )
    
    # Fit on training data
    mlca_runtime.fit_record(preprocessor, train[feature_cols], partition="train", y=None)
    
    # Transform validation data to verify
    _ = preprocessor.transform(val[feature_cols])
    
    # Save the fitted preprocessor
    mlca_runtime.save_model(preprocessor, "preprocessor.pkl")
    
    # Brief diagnostic output (≤5 lines)
    print(f"Train shape: {train.shape}")
    print(f"Val shape: {val.shape}")
    print(f"Number of features: {len(feature_cols)}")
    print(f"Excluded outcome columns: {outcome_cols}")

if __name__ == "__main__":
    main()
