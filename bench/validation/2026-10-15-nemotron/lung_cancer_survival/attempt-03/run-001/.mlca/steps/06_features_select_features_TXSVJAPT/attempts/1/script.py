import mlca_runtime
import pandas as pd
import pickle
import json
from lifelines import CoxPHFitter

# Set seed for reproducibility
mlca_runtime.set_seed(0)

# Obtain input paths
inputs = mlca_runtime.inputs()
train_path = inputs["train"]
val_path = inputs["val"]
preprocessor_path = inputs["05_preprocess_fit_preprocessing_3PYKV2MC/preprocessor.pkl"]
manifest_path = inputs["05_preprocess_fit_preprocessing_3PYKV2MC/manifest.json"]
protocol_path = inputs["_protocol"]

# Read data
train_df = pd.read_parquet(train_path)
val_df = pd.read_parquet(val_path)

# Read protocol to get column names and exclusions
protocol = json.loads(protocol_path.read_text())
task_info = protocol.get("task", {})
# Outcome columns from brief (provided in the prompt)
duration_col = "time"
event_col = "status"
target_col = "time"  # not used directly for survival
excluded_columns = protocol.get("excluded_columns", [])

# Load preprocessor
with open(preprocessor_path, "rb") as f:
    preprocessor = pickle.load(f)

# Helper to transform and keep column names
def transform_features(df):
    # Drop excluded columns if any
    if excluded_columns:
        df = df.drop(columns=[c for c in excluded_columns if c in df.columns], errors="ignore")
    # Apply preprocessor
    transformed = preprocessor.transform(df)
    # Convert to DataFrame with proper column names if possible
    if hasattr(transformed, "to_pandas"):
        # Already a DataFrame-like
        out = transformed
    elif hasattr(preprocessor, "get_feature_names_out"):
        try:
            feature_names = preprocessor.get_feature_names_out()
            out = pd.DataFrame(transformed, index=df.index, columns=feature_names)
        except Exception:
            out = pd.DataFrame(transformed, index=df.index)
    else:
        out = pd.DataFrame(transformed, index=df.index)
    return out

# Transform train and val features
X_train = transform_features(train_df)
X_val = transform_features(val_df)

# Ensure index alignment with original data
# Add duration and event columns for Cox fitting
train_cox = X_train.copy()
train_cox[duration_col] = train_df[duration_col].values
train_cox[event_col] = train_df[event_col].values

val_cox = X_val.copy()
val_cox[duration_col] = val_df[duration_col].values
val_cox[event_col] = val_df[event_col].values

# Univariate Cox screening
pvals = {}
for col in X_train.columns:
    try:
        cph_uni = CoxPHFitter()
        # Fit on subset: feature + duration + event
        df_uni = train_cox[[col, duration_col, event_col]].copy()
        cph_uni.fit(df_uni, duration_col=duration_col, event_col=event_col, show_progress=False)
        # Extract p-value for the covariate
        pval = cph_uni.summary.loc[col, "p"]
        pvals[col] = pval
    except Exception:
        # If fails, assign large p-value
        pvals[col] = 1.0

# Select features with p < 0.10, limit to top 20
selected = [col for col, p in pvals.items() if p < 0.10]
selected.sort(key=lambda c: pvals[c])  # ascending p-value
if len(selected) > 20:
    selected = selected[:20]

# Fallback: if none selected, use all features (should not happen)
if not selected:
    selected = list(X_train.columns)

print(f"Train shape: {train_df.shape}")
print(f"Selected features: {len(selected)}")
print(f"Selected (first 5): {selected[:5]}")

# Fit multivariate Cox on selected features
train_multi = train_cox[selected + [duration_col, event_col]].copy()
cph_multi = CoxPHFitter()
mlca_runtime.fit_record(
    cph_multi,
    train_multi,
    partition="train",
    duration_col=duration_col,
    event_col=event_col
)

# Save the fitted model
mlca_runtime.save_model(cph_multi, "selector.pkl")
