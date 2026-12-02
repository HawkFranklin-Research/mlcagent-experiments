import mlca_runtime
import pandas as pd
from lifelines import CoxPHFitter

def main():
    # Set seed for reproducibility
    mlca_runtime.set_seed(42)

    # Locate input data (assume a 'train' key points to a CSV file)
    inputs = mlca_runtime.inputs()
    train_path = inputs.get('train')
    if train_path is None:
        raise KeyError("Input dict must contain a 'train' key pointing to the training data.")
    train_df = pd.read_csv(train_path)

    # Expected columns: duration, event, and covariates
    if 'duration' not in train_df.columns or 'event' not in train_df.columns:
        raise ValueError("Training data must contain 'duration' and 'event' columns.")
    y_df = train_df[['duration', 'event']]
    X_df = train_df.drop(columns=['duration', 'event'])

    # Univariate Cox screening
    pvals = {}
    for col in X_df.columns:
        try:
            cph_uni = CoxPHFitter()
            cph_uni.fit(X_df[[col]].join(y_df), duration_col='duration', event_col='event')
            # Extract p-value for the covariate
            pval = cph_uni.summary.loc[col, 'p']
            pvals[col] = pval
        except Exception:
            # If fitting fails, assign a large p-value to exclude
            pvals[col] = 1.0

    # Select covariates with p < 0.10, keep at most 20 smallest p-values
    selected = [col for col, p in pvals.items() if p < 0.10]
    selected.sort(key=lambda c: pvals[c])
    if len(selected) > 20:
        selected = selected[:20]

    # Prepare final feature set
    X_selected = X_df[selected]
    # Combine selected features with outcome for fitting
    train_selected = X_selected.join(y_df)

    # Fit multivariable Cox model using the runtime helper
    cph_multi = CoxPHFitter()
    fitted_model = mlca_runtime.fit_record(
        estimator_or_pipeline=cph_multi,
        X=train_selected,
        partition='train',
        y=None  # outcome already included in train_selected
    )

    # Save the selector model
    mlca_runtime.save_model(fitted_model, name='selector.pkl')

if __name__ == '__main__':
    main()
