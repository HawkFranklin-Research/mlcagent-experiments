import mlca_runtime
import json
import pickle
import pandas as pd
from lifelines import CoxPHFitter

def main():
    # Set seed for reproducibility
    mlca_runtime.set_seed(0)

    # Obtain input paths
    inputs = mlca_runtime.inputs()
    train_path = inputs["train"]
    preprocessor_path = inputs["05_preprocess_fit_preprocessing_W47R0A6Y/preprocessor.pkl"]
    protocol_path = inputs["_protocol"]

    # Load data
    train_df = pd.read_parquet(train_path)

    # Load preprocessor
    with open(preprocessor_path, "rb") as f:
        preprocessor = pickle.load(f)

    # Load protocol to get column names
    protocol_json = json.loads(protocol_path.read_text())
    cols = protocol_json.get("columns", {})
    duration_col = cols.get("duration", "time")
    event_col = cols.get("event_column", "cens")
    target_col = cols.get("target", "time")  # not used directly

    # Apply preprocessor
    X_processed = preprocessor.transform(train_df)
    if not isinstance(X_processed, pd.DataFrame):
        X_processed = pd.DataFrame(X_processed, index=train_df.index)

    # Univariable Cox screening
    p_values = {}
    for feat in X_processed.columns:
        try:
            df_uni = X_processed[[feat]].copy()
            df_uni[duration_col] = train_df[duration_col].values
            df_uni[event_col] = train_df[event_col].values
            cph = CoxPHFitter()
            cph.fit(df_uni, duration_col=duration_col, event_col=event_col, show_progress=False)
            p = cph.summary.loc[feat, 'p']
        except Exception:
            p = 1.0
    p_values[feat] = p

    p_series = pd.Series(p_values)
    # Select features with p < 0.10, max 20
    selected = p_series[p_series < 0.10].index.tolist()
    if len(selected) > 20:
        selected = p_series.nsmallest(20).index.tolist()
    # Ensure at least one feature
    if not selected:
        selected = p_series.nsmallest(1).index.tolist()

    # Fit multivariate Cox on selected features
    X_multi = X_processed[selected].copy()
    X_multi[duration_col] = train_df[duration_col].values
    X_multi[event_col] = train_df[event_col].values

    cox = CoxPHFitter()
    fitted_cox = mlca_runtime.fit_record(
        cox,
        X_multi,
        partition='train',
        y=None,
        duration_col=duration_col,
        event_col=event_col
    )

    # Build selector package
    selector = {
        "preprocessor": preprocessor,
        "selected_features": selected,
        "cox_model": fitted_cox
    }

    # Save selector
    mlca_runtime.save_model(selector, "selector.pkl")

    # Brief console output (≤5 lines)
    print(f"Train rows: {train_df.shape[0]}")
    print(f"Processed features: {X_processed.shape[1]}")
    print(f"Selected features (p<0.10): {len(selected)}")
    if selected:
        print(f"Example selected: {selected[:3]}")

if __name__ == "__main__":
    main()
