import mlca_runtime
import pandas as pd
import pickle
import json
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

def main():
    # Set seed for reproducibility
    mlca_runtime.set_seed(42)
    
    # Obtain input paths
    inputs = mlca_runtime.inputs()
    
    # Load protocol to get target column and exclusions
    protocol_json = json.loads(inputs["_protocol"].read_text())
    target_column = "income"  # as specified in brief.columns.target
    excluded_columns = protocol_json.get("excluded_columns", [])
    
    # Load training data
    train_path = inputs["train"]
    train_df = pd.read_parquet(train_path)
    
    # Prepare features and target
    X = train_df.drop(columns=excluded_columns, errors='ignore')
    y = train_df[target_column]
    
    # Load preprocessing and selector components
    with open(inputs["05_preprocess_fit_preprocessing_8RC9967V/preprocessor.pkl"], 'rb') as f:
        preprocessor = pickle.load(f)
    with open(inputs["07_features_select_features_XP5K3QZV/selector.pkl"], 'rb') as f:
        selector = pickle.load(f)
    
    # Assemble pipeline
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('selector', selector),
        ('clf', LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000))
    ])
    
    # Fit on training data only
    mlca_runtime.fit_record(pipeline, X, partition='train', y=y)
    
    # Save the full pipeline
    mlca_runtime.save_model(pipeline, "model.pkl")
    
    # Brief output (allowed prints)
    print(f"Training samples: {len(train_df)}")
    print(f"Feature matrix shape: {X.shape}")

if __name__ == "__main__":
    main()
