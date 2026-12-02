import mlca_runtime
import pandas as pd
import pickle
import json
from lifelines import CoxPHFitter

# Set seed for reproducibility
mlca_runtime.set_seed(42)

# Obtain input paths
inputs = mlca_runtime.inputs()
output_dir = mlca_runtime.output_dir()

# Load protocol to confirm task details (not strictly needed for columns)
_protocol_path = inputs["_protocol"]
protocol = json.loads(_protocol_path.read_text())

# Outcome columns as specified in the brief
duration_col = "time"
event_col = "status"

# Load training and validation data
train_df = pd.read_parquet(inputs["train"])
val_df = pd.read_parquet(inputs["val"])

# Separate features and outcome columns
X_train_raw = train_df.drop(columns=[duration_col, event_col])
y_train = train_df[[duration_col, event_col]]
X_val_raw = val_df.drop(columns=[duration_col, event_col])
y_val = val_df[[duration_col, event_col]]

# Load preprocessor and selector
with open(inputs["05_preprocess_fit_preprocessing_G531C5H0/preprocessor.pkl"], "rb") as f:
    preprocessor = pickle.load(f)
with open(inputs["07_features_select_features_7E96AK71/selector.pkl"], "rb") as f:
    selector = pickle.load(f)

# Transform training features
X_train_pre = preprocessor.transform(X_train_raw)
X_train_sel = selector.transform(X_train_pre)

# Ensure we keep DataFrame structure with original index
if not isinstance(X_train_pre, pd.DataFrame):
    X_train_pre = pd.DataFrame(X_train_pre, index=X_train_raw.index)
if not isinstance(X_train_sel, pd.DataFrame):
    X_train_sel = pd.DataFrame(X_train_sel, index=X_train_pre.index)

# Combine selected features with outcome columns for lifelines fitting
X_train = pd.concat([X_train_sel, y_train.reset_index(drop=True)], axis=1)
X_train.index = X_train_raw.index

# Fit CoxPHFitter
cph = CoxPHFitter(penalizer=0.0)
mlca_runtime.fit_record(
    cph,
    X_train,
    partition="train",
    y=None,
    duration_col=duration_col,
    event_col=event_col
)

# Record concordance index on training data
cindex = cph.concordance_index_
mlca_runtime.record_metric(name="c_index", value=cindex, split="train")

# Define a pipeline that encapsulates preprocessing, selection, and the fitted model
class SurvivalPipeline:
    def __init__(self, preproc, selector, model):
        self.preprocessor = preproc
        self.selector = selector
        self.model = model

    def predict(self, X):
        """Return partial hazard predictions for raw feature DataFrame X."""
        X_proc = self.preprocessor.transform(X)
        X_sel = self.selector.transform(X_proc)
        return self.model.predict_partial_hazard(X_sel)

pipeline = SurvivalPipeline(preprocessor, selector, cph)

# Save the complete pipeline
mlca_runtime.save_model(pipeline, "model.pkl")

# Minimal console output (allowed)
print(f"Model saved. Train C-index: {cindex:.4f}")
