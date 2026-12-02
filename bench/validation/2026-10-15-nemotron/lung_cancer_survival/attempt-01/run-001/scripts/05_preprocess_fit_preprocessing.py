import mlca_runtime
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def main():
    mlca_runtime.set_seed(0)
    inputs = mlca_runtime.inputs()
    train_path = inputs["train"]
    val_path = inputs["val"]
    protocol_path = inputs["_protocol"]
    
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    
    import json
    with open(protocol_path, "r") as f:
        protocol = json.load(f)
    
    duration_col = protocol.get("duration")
    event_col = protocol.get("event_column")
    target_col = protocol.get("target")
    outcome_cols = set()
    if duration_col:
        outcome_cols.add(duration_col)
    if event_col:
        outcome_cols.add(event_col)
    if target_col:
        outcome_cols.add(target_col)
    outcome_cols.update(set(protocol.get("excluded_columns", [])))
    
    feature_cols = [c for c in train_df.columns if c not in outcome_cols]
    X_train = train_df[feature_cols].copy()
    X_val = val_df[feature_cols].copy()
    
    numeric_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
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
    
    fitted_preprocessor = mlca_runtime.fit_record(preprocessor, X_train, partition="train", y=None)
    _ = fitted_preprocessor.transform(X_val)  # validation transform (check)
    
    mlca_runtime.save_model(fitted_preprocessor, "preprocessor.pkl")
    
    print(f"Train shape: {X_train.shape}")
    print(f"Val shape: {X_val.shape}")
    print(f"Numeric features: {len(numeric_cols)}")
    print(f"Categorical features: {len(categorical_cols)}")

if __name__ == "__main__":
    main()
