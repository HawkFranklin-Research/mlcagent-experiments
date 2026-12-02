import mlca_runtime
import pandas as pd
import json
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def main():
    # Retrieve input paths
    inputs = mlca_runtime.inputs()
    train_path = inputs["train"]
    val_path = inputs["val"]
    protocol_path = inputs["_protocol"]
    
    # Load data
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    protocol = json.loads(protocol_path.read_text())
    
    # Determine outcome column(s) from protocol
    outcome_cols = []
    if "outcome_columns" in protocol:
        outcome_cols = protocol["outcome_columns"]
    elif "target" in protocol:
        outcome_cols = [protocol["target"]]
    elif "task" in protocol and "target" in protocol["task"]:
        outcome_cols = [protocol["task"]["target"]]
    else:
        # Fallback to the brief's target if not found (should not happen)
        outcome_cols = ["Class"]
    
    # Excluded columns from protocol
    excluded_cols = protocol.get("excluded_columns", [])
    
    # Feature columns: all except outcome and excluded
    feature_cols = [c for c in train_df.columns 
                    if c not in outcome_cols and c not in excluded_cols]
    X_train = train_df[feature_cols].copy()
    X_val = val_df[feature_cols].copy()
    
    # Identify numeric and categorical columns
    numeric_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X_train.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    
    # Define transformers
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    
    # Build ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols)
        ],
        remainder="drop"
    )
    
    # Fit on training data only
    mlca_runtime.fit_record(preprocessor, X_train, partition="train")
    
    # Transform validation data to verify (no further action needed)
    _ = preprocessor.transform(X_val)
    
    # Save the fitted preprocessor
    mlca_runtime.save_model(preprocessor, "preprocessor.pkl")
    
    # Brief diagnostic output (within limits)
    print(f"Train features shape: {X_train.shape}")
    print(f"Val features shape: {X_val.shape}")
    print(f"Numeric: {len(numeric_cols)}, Categorical: {len(categorical_cols)}")

if __name__ == "__main__":
    main()
