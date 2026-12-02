import mlca_runtime
import pickle
import json
import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif

def main():
    mlca_runtime.set_seed(42)
    inputs = mlca_runtime.inputs()
    
    # Load data
    train_df = pd.read_parquet(inputs['train'])
    val_df = pd.read_parquet(inputs['val'])
    
    # Load protocol
    protocol_json = inputs['_protocol'].read_text()
    protocol = json.loads(protocol_json)
    
    # Outcome and excluded columns from protocol (fallback to brief if missing)
    outcome_col = protocol.get('target', 'income')
    excluded_cols = protocol.get('excluded_columns', [])
    
    # Split features and target - only drop columns that exist
    train_cols_to_drop = [outcome_col] + [c for c in excluded_cols if c in train_df.columns]
    val_cols_to_drop = [outcome_col] + [c for c in excluded_cols if c in val_df.columns]
    y_train = train_df[outcome_col]
    X_train = train_df.drop(columns=train_cols_to_drop)
    y_val = val_df[outcome_col]
    X_val = val_df.drop(columns=val_cols_to_drop)
    
    # Load preprocessor
    with open(inputs['05_preprocess_fit_preprocessing_8RC9967V/preprocessor.pkl'], 'rb') as f:
        preprocessor = pickle.load(f)
    
    # Load manifest for feature names after preprocessing
    manifest = json.loads(inputs['05_preprocess_fit_preprocessing_8RC9967V/manifest.json'].read_text())
    feature_names = manifest.get('feature_names', None)
    
    # Transform
    X_train_trans = preprocessor.transform(X_train)
    X_val_trans = preprocessor.transform(X_val)
    
    # Convert to DataFrame preserving index
    if hasattr(X_train_trans, "toarray"):
        X_train_trans = X_train_trans.toarray()
        X_val_trans = X_val_trans.toarray()
    
    if feature_names is None:
        feature_names = [f'f{i}' for i in range(X_train_trans.shape[1])]
    X_train_df = pd.DataFrame(X_train_trans, index=X_train.index, columns=feature_names)
    X_val_df = pd.DataFrame(X_val_trans, index=X_val.index, columns=feature_names)
    
    # Determine k for SelectKBest
    n_features = X_train_df.shape[1]
    k = min(20, n_features)
    
    # Create selector
    selector = SelectKBest(score_func=mutual_info_classif, k=k)
    
    # Fit on training data using fit_record
    selector_fitted = mlca_runtime.fit_record(selector, X_train_df, partition='train', y=y_train)
    
    # Save selector model
    mlca_runtime.save_model(selector_fitted, "selector.pkl")
    
    # Brief output
    print(f"Selected {k} features out of {n_features}")

if __name__ == "__main__":
    main()
