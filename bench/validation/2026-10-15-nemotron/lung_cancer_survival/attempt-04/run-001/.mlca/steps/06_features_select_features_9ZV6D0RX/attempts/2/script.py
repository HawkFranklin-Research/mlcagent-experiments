import mlca_runtime
import pickle
import pandas as pd
import numpy as np
import json
from lifelines import CoxPHFitter

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Retrieve input paths
inputs = mlca_runtime.inputs()
train_path = inputs['train']
preprocessor_path = inputs['05_preprocess_fit_preprocessing_G531C5H0/preprocessor.pkl']
_protocol_path = inputs['_protocol']

# Load data
train_df = pd.read_parquet(train_path)
with open(preprocessor_path, 'rb') as f:
    preprocessor = pickle.load(f)

# Load protocol to confirm outcome columns (optional)
_protocol = json.loads(_protocol_path.read_text())
# Expected columns from brief/protocol
duration_col = 'time'
event_col = 'status'

# Apply preprocessing
X_processed = preprocessor.transform(train_df)
# Convert to DataFrame if possible
if isinstance(X_processed, np.ndarray):
    # Try to get feature names from preprocessor
    if hasattr(preprocessor, 'get_feature_names_out'):
        feature_names = preprocessor.get_feature_names_out()
    else:
        feature_names = [f'x{i}' for i in range(X_processed.shape[1])]
    X_processed = pd.DataFrame(X_processed, columns=feature_names, index=train_df.index)
else:
    # Already a DataFrame-like
    X_processed = pd.DataFrame(X_processed, index=train_df.index)

# Prepare dataframe for CoxPH (features + duration + event)
cox_df = X_processed.copy()
cox_df[duration_col] = train_df[duration_col].values
cox_df[event_col] = train_df[event_col].values

# Univariate Cox screening
p_values = {}
for col in X_processed.columns:
    try:
        cph_uni = CoxPHFitter(penalizer=0.0)
        cph_uni.fit(cox_df[[col, duration_col, event_col]],
                    duration_col=duration_col,
                    event_col=event_col)
        # Extract p-value for the covariate
        p = cph_uni.summary.loc[col, 'p']
        p_values[col] = p
    except Exception:
        # If fitting fails, assign large p-value
        p_values[col] = 1.0

# Select covariates with p < 0.10, limit to 20
selected = [col for col, p in p_values.items() if p < 0.10]
selected.sort(key=lambda c: p_values[c])  # ascending p-value
if len(selected) > 20:
    selected = selected[:20]

# Print brief info (allowed up to 5 short lines)
print(f"Train samples: {len(train_df)}")
print(f"Processed features: {X_processed.shape[1]}")
print(f"Selected covariates: {len(selected)}")

# Fit final Cox model on selected covariates
final_df = cox_df[selected + [duration_col, event_col]]
cph_final = CoxPHFitter(penalizer=0.0)
mlca_runtime.fit_record(cph_final, final_df, partition='train',
                        duration_col=duration_col, event_col=event_col)

# Save selector (list of selected column names) as model
mlca_runtime.save_model(selected, "selector.pkl")
