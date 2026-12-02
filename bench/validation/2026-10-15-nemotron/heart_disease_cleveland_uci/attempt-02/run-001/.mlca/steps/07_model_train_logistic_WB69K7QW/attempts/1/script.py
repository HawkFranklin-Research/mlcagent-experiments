import mlca_runtime
import pandas as pd
import pickle
import json
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

def main():
    inputs = mlca_runtime.inputs()
    output_dir = mlca_runtime.output_dir()
    
    # Load protocol (not strictly needed for columns but follow instruction)
    with open(inputs['_protocol'], 'r') as f:
        protocol = json.load(f)
    # Outcome column from brief / protocol
    target = 'heart_disease_binary'
    
    # Load data
    train_df = pd.read_parquet(inputs['train'])
    val_df = pd.read_parquet(inputs['val'])
    
    # Load preprocessor and selector
    with open(inputs['05_preprocess_fit_preprocessing_ZM767JFV/preprocessor.pkl'], 'rb') as f:
        preprocessor = pickle.load(f)
    with open(inputs['06_features_select_features_E7SF4FE3/selector.pkl'], 'rb') as f:
        selector = pickle.load(f)
    
    # Prepare features and labels
    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]
    X_val = val_df.drop(columns=[target])
    y_val = val_df[target]
    
    # Set seed for reproducibility
    mlca_runtime.set_seed(0)
    
    # Build pipeline
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('selector', selector),
        ('clf', LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000))
    ])
    
    # Fit on training data only
    mlca_runtime.fit_record(pipe, X_train, partition='train', y=y_train)
    
    # Evaluate on validation (optional, but record metric)
    val_proba = pipe.predict_proba(X_val)[:, 1]
    val_roc = roc_auc_score(y_val, val_proba)
    mlca_runtime.record_metric('roc_auc', val_roc, split='val')
    
    # Save the full pipeline
    mlca_runtime.save_model(pipe, 'model.pkl')
    
    # Minimal output
    print(f"Saved model.pkl; Train shape {X_train.shape}; Val ROC AUC {val_roc:.4f}")

if __name__ == "__main__":
    main()
