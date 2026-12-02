import mlca_runtime
import pandas as pd
from lifelines import CoxPHFitter

def main():
    # Set seed for reproducibility
    mlca_runtime.set_seed(42)

    # Locate input data
    inputs = mlca_runtime.inputs()
    train_path = inputs.get('train')
    if train_path is None:
        raise KeyError("Input dict must contain a 'train' key pointing to the training data.")
    train_df = pd.read_csv(train_path)

    # Validate required columns
    if 'duration' not in train_df.columns or 'event' not in train_df.columns:
        raise ValueError("Training data must contain 'duration' and 'event' columns.")
    y_df = train_df[['duration', 'event']]
    X_df = train_df.drop(columns=['duration', 'event'])

    # Univariate Cox screening using mlca_runtime.fit_record
    pvals = {}
    for col in X_df.columns:
        X_uni = train_df[[col]]
        try:
            fitted_uni = mlca_runtime.fit_record(
                estimator_or_pipeline=CoxPHFitter(),
                X=X_uni,
                y=y_df,
                partition='train'
            )
            pval = fitted_uni.summary.loc[col, 'p']
            pvals[col] = pval
        except Exception:
            pvals[col] = 1.0

    # Select covariates with p < 0.10, keep at most 20 smallest p-values
    selected = [col for col, p in pvals.items() if p < 0.10]
    selected.sort(key=lambda c: pvals[c])
    if len(selected) > 20:
        selected = selected[:20]

    # Prepare final feature set
    X_selected = X_df[selected]

    # Fit multivariable Cox model using mlca_runtime.fit_record
    fitted_multi = mlca_runtime.fit_record(
        estimator_or_pipeline=CoxPHFitter(),
        X=X_selected,
        y=y_df,
        partition='train'
    )

    # Save the selector model
    mlca_runtime.save_model(fitted_multi, name='selector.pkl')

if __name__ == '__main__':
    main()
