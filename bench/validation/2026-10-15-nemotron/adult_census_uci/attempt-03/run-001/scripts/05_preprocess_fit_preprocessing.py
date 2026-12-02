import mlca_runtime
import pandas as pd
import json
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def main():
    mlca_runtime.set_seed(42)
    inputs = mlca_runtime.inputs()
    train_path = inputs['train']
    val_path = inputs['val']
    protocol_path = inputs['_protocol']
    
    # Load data
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    
    # Load protocol (as instructed)
    _ = json.loads(protocol_path.read_text())
    
    # Outcome and excluded columns from the brief
    target_col = "income"
    excluded_cols = ["marital-status"]
    
    # Feature columns
    feature_cols = [c for c in train_df.columns if c not in ([target_col] + excluded_cols)]
    
    # Numeric vs categorical
    numeric_cols = train_df[feature_cols].select_dtypes(include=['number']).columns.tolist()
    categorical_cols = train_df[feature_cols].select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Preprocessing pipelines
    numeric_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_pipe, numeric_cols),
            ('cat', categorical_pipe, categorical_cols)
        ],
        remainder='drop'
    )
    
    # Fit on training data
    X_train = train_df[feature_cols]
    mlca_runtime.fit_record(preprocessor, X_train, partition='train')
    
    # Check transformation on validation data
    X_val = val_df[feature_cols]
    _ = preprocessor.transform(X_val)  # result not stored
    
    # Save the fitted preprocessor
    mlca_runtime.save_model(preprocessor, "preprocessor.pkl")
    
    # Brief diagnostics (≤5 lines)
    print(f"Train shape: {train_df.shape}")
    print(f"Val shape: {val_df.shape}")
    print(f"Numeric features: {len(numeric_cols)}")
    print(f"Categorical features: {len(categorical_cols)}")
    print("Preprocessor saved as preprocessor.pkl")

if __name__ == "__main__":
    main()
