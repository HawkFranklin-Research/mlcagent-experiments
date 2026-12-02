import mlca_runtime
import pandas as pd
import pickle
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

def main():
    # Set seed for reproducibility
    mlca_runtime.set_seed(0)

    # Obtain input paths
    inputs = mlca_runtime.inputs()
    train_path = inputs["train"]
    preprocessor_path = inputs["05_preprocess_fit_preprocessing_MDC2359K/preprocessor.pkl"]
    selector_path = inputs["06_features_select_features_P16PCF54/selector.pkl"]

    # Load training data
    train_df = pd.read_parquet(train_path)

    # Load preprocessing and selection objects
    with open(preprocessor_path, "rb") as f:
        preprocessor = pickle.load(f)
    with open(selector_path, "rb") as f:
        selector = pickle.load(f)

    # Identify target column from brief and protocol
    target_col = "Class"

    # Separate features and target
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]

    # Build the full pipeline: preprocessing -> selector -> LogisticRegression
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("selector", selector),
        ("clf", LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000))
    ])

    # Fit the pipeline on the training split using the runtime helper
    mlca_runtime.fit_record(pipeline, X_train, partition="train", y=y_train)

    # Save the trained pipeline as the required model output
    mlca_runtime.save_model(pipeline, "model.pkl")

    # Brief diagnostic output (within allowed limits)
    print(f"Train shape: {X_train.shape}")
    print(f"Number of classes: {y_train.nunique()}")

if __name__ == "__main__":
    main()
