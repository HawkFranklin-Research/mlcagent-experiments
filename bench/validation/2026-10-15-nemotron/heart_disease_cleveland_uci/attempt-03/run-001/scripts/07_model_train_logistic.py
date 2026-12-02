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

    # Load protocol to confirm target column (though target is known from brief)
    protocol_path = inputs["_protocol"]
    protocol = json.loads(protocol_path.read_text())
    target_col = protocol.get("outcome_columns", ["heart_disease_binary"])[0]

    # Load training and validation data
    train_df = pd.read_parquet(inputs["train"])
    val_df = pd.read_parquet(inputs["val"])

    # Separate features and target
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_val = val_df.drop(columns=[target_col])
    y_val = val_df[target_col]

    # Load preprocessor and selector
    preprocessor = pickle.load(inputs["05_preprocess_fit_preprocessing_ZEZ190D2/preprocessor.pkl"].open('rb'))
    selector = pickle.load(inputs["06_features_select_features_VPSS6MDZ/selector.pkl"].open('rb'))

    # Construct pipeline: preprocessing -> selector -> LogisticRegression
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('selector', selector),
        ('clf', LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000))
    ])

    # Fit pipeline on training data only
    mlca_runtime.fit_record(pipeline, X_train, partition='train', y=y_train)

    # Save the full pipeline as required output
    mlca_runtime.save_model(pipeline, "model.pkl")

if __name__ == "__main__":
    main()
