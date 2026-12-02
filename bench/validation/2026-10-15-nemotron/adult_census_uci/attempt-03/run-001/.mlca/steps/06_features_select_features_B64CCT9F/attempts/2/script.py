import mlca_runtime
import pandas as pd
import pickle
import json
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.preprocessing import LabelEncoder

def main():
    mlca_runtime.set_seed(0)
    inputs = mlca_runtime.inputs()

    # Load declared inputs
    train_df = pd.read_parquet(inputs['train'])
    val_df = pd.read_parquet(inputs['val'])
    with open(inputs['05_preprocess_fit_preprocessing_8RC9967V/preprocessor.pkl'], 'rb') as f:
        preprocessor = pickle.load(f)
    _ = json.loads(inputs['_protocol'].read_text())  # read as required
    manifest_path = inputs['05_preprocess_fit_preprocessing_8RC9967V/manifest.json']
    with open(manifest_path, 'r') as f:
        _ = json.load(f)  # read as required

    # Target and exclusions from brief (as given)
    target_col = 'income'
    excluded_cols = ['marital-status']

    # Prepare feature frames (drop target and excluded columns)
    feature_cols = [c for c in train_df.columns if c not in excluded_cols and c != target_col]
    X_train_raw = train_df[feature_cols].copy()
    X_val_raw = val_df[feature_cols].copy()
    y_train_raw = train_df[target_col]

    # Apply preprocessor (already fitted)
    X_train_trans_arr = preprocessor.transform(X_train_raw)
    X_val_trans_arr = preprocessor.transform(X_val_raw)

    # Get feature names after transformation
    if hasattr(preprocessor, 'get_feature_names_out'):
        feat_names = preprocessor.get_feature_names_out()
    else:
        feat_names = [f'x{i}' for i in range(X_train_trans_arr.shape[1])]

    X_train_trans = pd.DataFrame(X_train_trans_arr, index=X_train_raw.index, columns=feat_names)
    X_val_trans = pd.DataFrame(X_val_trans_arr, index=X_val_raw.index, columns=feat_names)

    # Encode target for mutual information (requires integer labels)
    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw)

    # Determine number of features and k for SelectKBest
    n_features = X_train_trans.shape[1]
    k = min(20, n_features)

    # Mutual information based feature selection
    selector = SelectKBest(score_func=mutual_info_classif, k=k)

    # Fit on training data via fit_record (no fitting on validation/test)
    mlca_runtime.fit_record(selector, X_train_trans, partition='train', y=y_train)

    # Save the selector model
    mlca_runtime.save_model(selector, 'selector.pkl')

    # Brief diagnostics (limited to a few lines)
    print(f'Train rows: {len(train_df)}')
    print(f'Features after preprocessing: {n_features}')
    print(f'Selected k={k}')

if __name__ == '__main__':
    main()
