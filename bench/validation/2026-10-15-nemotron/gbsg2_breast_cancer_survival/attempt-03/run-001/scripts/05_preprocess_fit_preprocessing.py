import mlca_runtime
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def main():
    # Set seed for reproducibility
    mlca_runtime.set_seed(0)
    
    # Obtain input paths
    inputs = mlca_runtime.inputs()
    train_path = inputs["train"]
    val_path = inputs["val"]
    proto_path = inputs["_protocol"]
    
    # Read data
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    
    # Read protocol (not strictly needed for preprocessing, but follows instruction)
    import json
    _ = json.loads(proto_path.read_text())  # placeholder; we rely on brief for column names
    
    # Outcome columns as specified in the brief
    duration_col = "time"
    event_col = "cens"
    outcome_cols = [c for c in [duration_col, event_col] if c in train_df.columns]
    
    # Features: exclude outcome columns
    feature_cols = [c for c in train_df.columns if c not in outcome_cols]
    X_train = train_df[feature_cols].copy()
    X_val = val_df[feature_cols].copy()
    
    # Identify numeric and categorical columns
    numeric_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X_train.select_dtypes(exclude=["number"]).columns.tolist()
    
    # Build preprocessing pipelines
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols)
        ],
        remainder="drop"
    )
    
    # Fit on training data using fit_record
    mlca_runtime.fit_record(preprocessor, X_train, partition="train")
    
    # Transform validation data to check (no fitting)
    X_val_transformed = preprocessor.transform(X_val)
    # Brief diagnostics (≤5 lines)
    print(f"Train features shape: {X_train.shape}")
    print(f"Val features shape: {X_val.shape}")
    print(f"Val transformed shape: {X_val_transformed.shape}")
    
    # Save the preprocessor model
    mlca_runtime.save_model(preprocessor, "preprocessor.pkl")

if __name__ == "__main__":
    main()
