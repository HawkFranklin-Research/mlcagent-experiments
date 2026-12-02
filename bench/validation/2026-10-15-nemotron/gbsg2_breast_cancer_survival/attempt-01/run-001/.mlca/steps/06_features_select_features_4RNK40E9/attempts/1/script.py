import mlca_runtime
import pickle
import pandas as pd
import numpy as np
import lifelines
import json

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Retrieve input paths
inputs = mlca_runtime.inputs()
train_path = inputs["train.parquet"]
val_path = inputs["val.parquet"]
preprocessor_path = inputs["05_preprocess_fit_preprocessing_7ABMPGMS/preprocessor.pkl"]
manifest_path = inputs["05_preprocess_fit_preprocessing_7ABMPGMS/manifest.json"]
protocol_path = inputs["_protocol"]

# Load protocol to get outcome columns and exclusions
with open(protocol_path, "r") as f:
    protocol = json.load(f)

# Extract outcome columns (try common locations)
duration_col = (
    protocol.get("duration_column")
    or protocol.get("columns", {}).get("duration")
    or protocol.get("duration")
)
event_col = (
    protocol.get("event_column")
    or protocol.get("columns", {}).get("event_column")
    or protocol.get("event")
)
excluded_cols = protocol.get("excluded_columns", [])

# Load data
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)

# Load preprocessor
with open(preprocessor_path, "rb") as f:
    preprocessor = pickle.load(f)

# Separate raw features (drop outcome and excluded columns)
def get_features(df):
    cols_to_drop = [c for c in [duration_col, event_col] if c in df.columns]
    cols_to_drop += [c for c in excluded_cols if c in df.columns]
    return df.drop(columns=cols_to_drop, errors="ignore")

X_train_raw = get_features(train_df)
X_val_raw = get_features(val_df)

# Transform features
X_train_trans = preprocessor.transform(X_train_raw)
X_val_trans = preprocessor.transform(X_val_raw)

# Obtain feature names after transformation
if hasattr(preprocessor, "get_feature_names_out"):
    feature_names = preprocessor.get_feature_names_out(X_train_raw.columns)
else:
    feature_names = [f"x{i}" for i in range(X_train_trans.shape[1])]

# Build DataFrames preserving original index
X_train = pd.DataFrame(
    X_train_trans, index=X_train_raw.index, columns=feature_names
)
X_val = pd.DataFrame(
    X_val_trans, index=X_val_raw.index, columns=feature_names
)

# Univariate Cox screening (p < 0.10, max 20 features)
p_values = {}
for feat in X_train.columns:
    # Assemble dataframe with feature + outcome
    df_uni = X_train[[feat]].copy()
    df_uni[duration_col] = train_df[duration_col].values
    df_uni[event_col] = train_df[event_col].values

    cph = lifelines.CoxPHFitter()
    # Use fit_record as required
    fitted_cph = mlca_runtime.fit_record(
        cph,
        df_uni,
        partition="train",
        y=None,
        duration_col=duration_col,
        event_col=event_col,
        show_progress=False,
    )
    # Extract p-value for the feature
    p_val = fitted_cph.summary.loc[feat, "p"]
    p_values[feat] = p_val

# Select features with p < 0.10
selected = [f for f, p in p_values.items() if p < 0.10]
# Limit to at most 20 features (choose lowest p-values if more)
if len(selected) > 20:
    selected = sorted(selected, key=lambda f: p_values[f])[:20]

# Brief logging (max 5 lines)
print(f"Train samples: {X_train.shape[0]}, features after preprocessing: {X_train.shape[1]}")
print(f"Selected features for Cox: {len(selected)}")

# Fit final Cox model on selected features using training data only
df_final = X_train[selected].copy()
df_final[duration_col] = train_df[duration_col].values
df_final[event_col] = train_df[event_col].values

final_cph = lifelines.CoxPHFitter()
final_fitted = mlca_runtime.fit_record(
    final_cph,
    df_final,
    partition="train",
    y=None,
    duration_col=duration_col,
    event_col=event_col,
    show_progress=False,
)

# Save the trained model as selector.pkl
mlca_runtime.save_model(final_fitted, "selector.pkl")

# Optional: record concordance index on train (not required but harmless)
c_index = final_fitted.concordance_index_
mlca_runtime.record_metric(name="c_index", value=c_index, split="train")
