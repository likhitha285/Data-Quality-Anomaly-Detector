import pandas as pd
import numpy as np
import os


N_ROWS = 10000

PROJECT_PATH = r"C:\Users\V LIKHITHA\Downloads\Abacus Insights" 
FILE_NAME = 'raw_payer_data_10k.csv'
FILE_PATH = os.path.join(PROJECT_PATH, FILE_NAME)


def generate_mock_data_v3(n_rows):
    print("1. Generating 10,000-row dataset...")
    np.random.seed(42)
    names = ['John Smith', 'Jane Doe', 'Michael Johnson', 'Emily Davis', 'Chris Lee']
    cities = ['Boston', 'New York', 'Chicago', 'Atlanta', 'Dallas']
    
    data = pd.DataFrame({
        'claim_id': [f'CLM{i:05d}' for i in range(n_rows)],
        'patient_id': np.random.randint(10000, 99999, n_rows),
        'date_of_service': pd.to_datetime('2025-01-01') + pd.to_timedelta(np.random.randint(1, 365, n_rows), unit='D'),
        # NOTE: claim_amount is initially a float (numeric)
        'claim_amount': np.random.lognormal(mean=7.5, sigma=1.0, size=n_rows).round(2),
        'procedure_code': np.random.choice(['99203', '80053', '99214', '71045', '45380'], size=n_rows, p=[0.25, 0.2, 0.3, 0.15, 0.1]),
        'zip_code': np.random.randint(10001, 99999, n_rows).astype(str),
        'date_of_birth': pd.to_datetime('1960-01-01') - pd.to_timedelta(np.random.randint(1, 25000, n_rows), unit='D'),
        'provider_npi': np.random.randint(1000000000, 9999999999, n_rows, dtype=np.int64).astype(str), 
        'diagnosis_code': np.random.choice(['E11.9', 'I10', 'J45.909', 'Z98.89'], size=n_rows, p=[0.4, 0.3, 0.2, 0.1]),
        'billed_amount': (np.random.lognormal(mean=8.0, sigma=1.2, size=n_rows) * 1.5).round(2),
        'denial_reason_code': np.random.choice(['CO-45', 'PR-204', 'N/A'], size=n_rows, p=[0.1, 0.1, 0.8]),
        'patient_name': np.random.choice(names, size=n_rows),
        'patient_city': np.random.choice(cities, size=n_rows),
        'service_line_count': np.random.randint(1, 15, n_rows),
        'provider_type': np.random.choice(['Hospital', 'Physician Group', 'Lab'], size=n_rows, p=[0.4, 0.4, 0.2]),
    })

   
    duplicate_claims = data.loc[np.random.choice(data.index, size=int(0.03 * n_rows), replace=False)].copy()
    data = pd.concat([data, duplicate_claims], ignore_index=True)
    data.loc[np.random.choice(data.index, size=int(0.05 * len(data)), replace=False), 'zip_code'] = np.nan
    data.loc[np.random.choice(data.index, size=int(0.03 * len(data)), replace=False), 'provider_npi'] = np.nan


    low_value_high_line_idx = data[(data['claim_amount'] < 100) & (data['service_line_count'] < 3)].index[0]
    data.loc[low_value_high_line_idx, 'service_line_count'] = 30 
    
   
    data.loc[data[data['claim_amount'] < 500].index[0], 'billed_amount'] *= 100

    
    data.loc[100, 'claim_amount'] = '2000 USD' 
    data.loc[200, 'patient_name'] = 'john smith ' 
    data.loc[300, 'patient_city'] = 'Chicgo' 
    data.loc[400, 'provider_type'] = 'Hosp.' 

    return data.sample(frac=1).reset_index(drop=True)


if __name__ == '__main__':
    
    os.makedirs(PROJECT_PATH, exist_ok=True)
    
  
    df_raw = generate_mock_data_v3(N_ROWS)
    
    
    df_raw.to_csv(FILE_PATH, index=False)
    print(f"\nDataset successfully generated and saved to: {FILE_PATH}")
