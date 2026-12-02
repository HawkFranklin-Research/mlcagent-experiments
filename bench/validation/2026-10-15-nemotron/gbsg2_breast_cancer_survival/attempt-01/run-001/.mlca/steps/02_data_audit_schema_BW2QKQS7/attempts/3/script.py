import mlca_runtime
import pandas as pd
import json

def main():
    # Set seed for reproducibility
    mlca_runtime.set_seed(0)
    
    # Obtain input paths
    inputs = mlca_runtime.inputs()
    data_path = inputs['gbsg2_breast_cancer_survival']
    protocol_path = inputs['_protocol']
    
    # Load data
    df = pd.read_csv(data_path)
    
    # Load protocol (not used further but required to read)
    with open(protocol_path, 'r') as f:
        protocol = json.load(f)
    
    # Build column-wise summary
    rows = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        n_unique = df[col].nunique(dropna=True)
        n_missing = df[col].isna().sum()
        pct_missing = (n_missing / len(df)) * 100 if len(df) > 0 else 0.0
        # Round to 4 significant digits
        pct_missing_rounded = float(f'{pct_missing:.4g}')
        rows.append({
            'name': col,
            'dtype': dtype,
            'n_unique': n_unique,
            'n_missing': int(n_missing),
            'pct_missing': pct_missing_rounded
        })
    summary_df = pd.DataFrame(rows, columns=['name', 'dtype', 'n_unique', 'n_missing', 'pct_missing'])
    
    # Save the summary table as schema.json
    mlca_runtime.save_table(summary_df, "schema.json")
    
    # Record required facts
    n_rows = len(df)
    n_columns = len(df.columns)
    missing_total = int(df.isna().sum().sum())
    mlca_runtime.record_fact_candidate('n_rows', n_rows, unit=None, source='schema.json')
    mlca_runtime.record_fact_candidate('n_columns', n_columns, unit=None, source='schema.json')
    mlca_runtime.record_fact_candidate('missing.total', missing_total, unit=None, source='schema.json')
    
    # Limited diagnostic output (max 5 lines)
    print(f'Dataset shape: {n_rows} rows × {n_columns} columns')
    print(f'Total missing values: {missing_total}')

if __name__ == '__main__':
    main()
