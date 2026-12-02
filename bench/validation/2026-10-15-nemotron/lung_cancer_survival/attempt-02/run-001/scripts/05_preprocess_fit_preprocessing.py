import mlca_runtime
import pandas as pd
import json
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def main():
    mlca_runtime.set_seed(0)
    inputs = mlca_runtime.inputs()
    train_df = pd.read_parquet(inputs['train'])
    val_df = pd.read_parquet(inputs['val'])
    with open(inputs['_protocol'], 'r') as f:
        proto = json.load(f)

    # outcome columns from the brief inside the protocol
    duration_col = proto['columns']['duration']
    event_col = proto['columns']['event_column']
    outcome_cols = [duration_col, event_col]
    excluded_cols = proto.get('excluded_columns', [])

    # columns to preprocess (exclude outcome and any explicitly excluded)
    feature_cols = [c for c in train_df.columns if c not in outcome_cols and c not in excluded_cols]
    X_train = train_df[feature_cols]
    X_val = val_df[feature_cols]

    # identify column types
    numeric_cols = X_train.select_dtypes(include=['number']).columns
    categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns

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

    # fit on training data only
    mlca_runtime.fit_record(preprocessor, X_train, partition='train')

    # quick check on validation (output not stored)
    _ = preprocessor.transform(X_val)

    # save the fitted preprocessor
    mlca_runtime.save_model(preprocessor, 'preprocessor.pkl')

    # brief diagnostic output (≤5 lines)
    print(f'Train rows: {len(train_df)}')
    print(f'Numeric features: {len(numeric_cols)}')
    print(f'Categorical features: {len(categorical_cols)}')

if __name__ == '__main__':
    main()
