import mlca_runtime
import pandas as pd
import numpy as np
import json

# Set seed for reproducibility
mlca_runtime.set_seed(0)

# Obtain input paths
inputs = mlca_runtime.inputs()
data_path = inputs["gbsg2_breast_cancer_survival"]
protocol_path = inputs["_protocol"]

# Load data
df = pd.read_csv(data_path)

# Load protocol to get brief information
protocol_json = json.loads(protocol_path.read_text())
# The brief is provided in the problem statement; we replicate it here
brief = {
    "answers": {
        "aim": "Predict the recorded outcome using the declared features",
        "duration": "time",
        "event_column": "cens",
        "repeated_subjects": "no",
        "target": "time",
        "unit": "One subject",
    },
    "columns": {"duration": "time", "event_column": "cens", "target": "time"},
    "primary_data": "gbsg2_breast_cancer_survival",
    "task": {"type": "survival", "n_classes": None, "primary_metric": "c_index"},
    "excluded_columns": [],
}
duration_col = brief["columns"]["duration"]
event_col = brief["columns"]["event_column"]
target_col = brief["columns"]["target"]

# Determine grouping columns (outcome columns with few unique values)
group_cols = []
for col in (duration_col, event_col, target_col):
    if col in df.columns:
        uniq = df[col].dropna().unique()
        if len(uniq) <= 10:  # consider useful for grouping
            group_cols.append(col)
# Deduplicate while preserving order
group_cols = list(dict.fromkeys(group_cols))

def compute_summary(data_frame):
    """Return summary DataFrame for numeric and categorical columns."""
    numeric_cols = data_frame.select_dtypes(include=[np.number]).columns.tolist()
    # Treat bool as categorical
    categorical_cols = data_frame.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    # Ensure bool not double-counted
    categorical_cols = [c for c in categorical_cols if c not in numeric_cols]

    rows = []
    for col in numeric_cols:
        series = data_frame[col]
        vals = series.dropna()
        if len(vals) == 0:
            mean = sd = median = min_val = max_val = np.nan
        else:
            mean = vals.mean()
            sd = vals.std(ddof=0)  # population std as per typical EDA
            median = vals.median()
            min_val = vals.min()
            max_val = vals.max()
        n_missing = series.isna().sum()
        rows.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "mean": mean,
                "sd": sd,
                "min": min_val,
                "median": median,
                "max": max_val,
                "n_missing": int(n_missing),
                "n_levels": np.nan,
                "top_level": np.nan,
                "top_level_share": np.nan,
            }
        )
    for col in categorical_cols:
        series = data_frame[col]
        vals = series.dropna()
        n_missing = series.isna().sum()
        n_levels = vals.nunique()
        if n_levels > 0:
            top_level = vals.value_counts().index[0]
            top_level_share = vals.value_counts().iloc[0] / len(vals)
        else:
            top_level = np.nan
            top_level_share = np.nan
        rows.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "mean": np.nan,
                "sd": np.nan,
                "min": np.nan,
                "median": np.nan,
                "max": np.nan,
                "n_missing": int(n_missing),
                "n_levels": int(n_levels),
                "top_level": top_level,
                "top_level_share": top_level_share,
            }
        )
    summary = pd.DataFrame(
        rows,
        columns=[
            "column",
            "dtype",
            "mean",
            "sd",
            "min",
            "median",
            "max",
            "n_missing",
            "n_levels",
            "top_level",
            "top_level_share",
        ],
    )
    # Apply 4-significant-digit rounding to float columns
    def round_4sig(x):
        if pd.isna(x):
            return np.nan
        if x == 0:
            return 0.0
        return float(f"{x:.4g}")
    for col in ["mean", "sd", "min", "median", "max", "top_level_share"]:
        summary[col] = summary[col].apply(round_4sig)
    # Convert top_level to string, replacing NaN with empty string
    summary["top_level"] = summary["top_level"].fillna("").astype(str)
    return summary

# Build rows with optional grouping
all_rows = []
if not group_cols:
    # Overall summary only
    summary_df = compute_summary(df)
    summary_df["group_col"] = ""
    summary_df["group_val"] = ""
    all_rows.append(summary_df)
else:
    # Overall summary
    overall_summary = compute_summary(df)
    overall_summary["group_col"] = ""
    overall_summary["group_val"] = ""
    all_rows.append(overall_summary)
    # Per-group summaries
    for gcol in group_cols:
        for val in df[gcol].dropna().unique():
            sub_df = df[df[gcol] == val]
            sub_summary = compute_summary(sub_df)
            sub_summary["group_col"] = gcol
            sub_summary["group_val"] = str(val)
            all_rows.append(sub_summary)

final_summary = pd.concat(all_rows, ignore_index=True)
# Reorder columns for clarity
final_summary = final_summary[
    [
        "group_col",
        "group_val",
        "column",
        "dtype",
        "mean",
        "sd",
        "min",
        "median",
        "max",
        "n_missing",
        "n_levels",
        "top_level",
        "top_level_share",
    ]
]

# Save the summary table
mlca_runtime.save_table(final_summary, "distributions.csv")

# Record facts
n_numeric = final_summary[
    final_summary["dtype"].apply(lambda x: np.issubdtype(np.dtype(x), np.number))
]["column"].nunique()
n_categorical = final_summary[
    ~final_summary["dtype"].apply(lambda x: np.issubdtype(np.dtype(x), np.number))
]["column"].nunique()

mlca_runtime.record_fact_candidate(
    key="n_numeric", value=int(n_numeric), unit=None, source="distributions.csv"
)
mlca_runtime.record_fact_candidate(
    key="n_categorical", value=int(n_categorical), unit=None, source="distributions.csv"
)

# Brief console output (max 5 lines)
print(f"Data shape: {df.shape}")
print(f"Numeric columns: {n_numeric}")
print(f"Categorical columns: {n_categorical}")
print(f"Summary rows: {len(final_summary)}")
print(f"Saved distributions.csv")
