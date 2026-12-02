import mlca_runtime
import json
import pickle
import pandas as pd
from lifelines import CoxPHFitter

def main():
    mlca_runtime.set_seed(0)

    inputs = mlca_runtime.inputs()
    train_path = inputs["train"]
    preprocessor_path = inputs["05_preprocess_fit_preprocessing_W47R0A6Y/preprocessor.pkl"]
    protocol_path = inputs["_protocol"]

    train_df = pd.read_parquet(train_path)

    with open(preprocessor_path, "rb") as f:
        preprocessor = pickle.load(f)

    protocol_json = json.loads(protocol_path.read_text())
    cols = protocol_json.get("columns", {})
    duration_col = cols.get("duration", "time")
    event_col = cols.get("event_column", "cens")

    # Preprocess training data
    X_processed = preprocessor.transform(train_df)
    if not isinstance(X_processed, pd.DataFrame):
        X_processed = pd.DataFrame(X_processed, index=train_df.index)

    # Univariable Cox p-values using fit_record
    p_values = {}
    for feat in X_processed.columns:
        df_uni = X_processed[[feat]].copy()
        df_uni[duration_col] = train_df[duration_col]
        df_uni[event_col] = train_df[event_col]
        cph = CoxPHFitter()
        fitted = mlca_runtime.fit_record(
            cph,
            df_uni,
            partition='train',
            y=None,
            duration_col=duration_col,
            event_col=event_col
        )
        try:
            p = fitted.summary.loc[feat, 'p']
        except Exception:
            p = 1.0
        p_values[feat] = p

    p_series = pd.Series(p_values)
    selected = p_series[p_series < 0.10].index.tolist()
    if len(selected) > 20:
        selected = p_series.nsmallest(20).index.tolist()
    if not selected:
        selected = p_series.nsmallest(1).index.tolist()

    # Multivariable Cox on selected features
    X_multi = X_processed[selected].copy()
    X_multi[duration_col] = train_df[duration_col]
    X_multi[event_col] = train_df[event_col]

    cox = CoxPHFitter()
    fitted_cox = mlca_runtime.fit_record(
        cox,
        X_multi,
        partition='train',
        y=None,
        duration_col=duration_col,
        event_col=event_col
    )

    selector = {
        "preprocessor": preprocessor,
        "selected_features": selected,
        "cox_model": fitted_cox
    }

    mlca_runtime.save_model(selector, "selector.pkl")

    print(f"Train rows: {train_df.shape[0]}")
    print(f"Processed features: {X_processed.shape[1]}")
    print(f"Selected features (p<0.10): {len(selected)}")
    if selected:
        print(f"Example selected: {selected[:3]}")

if __name__ == "__main__":
    main()
