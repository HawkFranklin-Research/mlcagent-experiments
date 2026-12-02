import mlca_runtime
import pandas as pd
import pickle
import json
from lifelines import CoxPHFitter

mlca_runtime.set_seed(42)

inputs = mlca_runtime.inputs()
output_dir = mlca_runtime.output_dir()

_protocol_path = inputs["_protocol"]
protocol = json.loads(_protocol_path.read_text())

duration_col = "time"
event_col = "status"

train_df = pd.read_parquet(inputs["train"])
val_df = pd.read_parquet(inputs["val"])

X_train_raw = train_df.drop(columns=[duration_col, event_col])
y_train = train_df[[duration_col, event_col]]

with open(inputs["05_preprocess_fit_preprocessing_G531C5H0/preprocessor.pkl"], "rb") as f:
    preprocessor = pickle.load(f)
with open(inputs["07_features_select_features_7E96AK71/selector.pkl"], "rb") as f:
    selector = pickle.load(f)

X_train_pre = preprocessor.transform(X_train_raw)
if not isinstance(X_train_pre, pd.DataFrame):
    X_train_pre = pd.DataFrame(X_train_pre, index=X_train_raw.index)
else:
    X_train_pre.index = X_train_raw.index

X_train_sel = selector.transform(X_train_pre)
if not isinstance(X_train_sel, pd.DataFrame):
    X_train_sel = pd.DataFrame(X_train_sel, index=X_train_pre.index)
else:
    X_train_sel.index = X_train_pre.index

X_train = pd.concat([X_train_sel, y_train], axis=1)

cph = CoxPHFitter(penalizer=0.0)
mlca_runtime.fit_record(
    cph,
    X_train,
    partition="train",
    y=None,
    duration_col=duration_col,
    event_col=event_col
)

cindex = cph.concordance_index_
mlca_runtime.record_metric(name="c_index", value=cindex, split="train")

class SurvivalPipeline:
    def __init__(self, preproc, selector, model):
        self.preprocessor = preproc
        self.selector = selector
        self.model = model

    def predict(self, X):
        X_proc = self.preprocessor.transform(X)
        X_sel = self.selector.transform(X_proc)
        return self.model.predict_partial_hazard(X_sel)

pipeline = SurvivalPipeline(preprocessor, selector, cph)
mlca_runtime.save_model(pipeline, "model.pkl")

print(f"Model saved. Train C-index: {cindex:.4f}")
