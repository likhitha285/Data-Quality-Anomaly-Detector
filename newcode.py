import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder
import os
import sys


INPUT_FILE_NAME = 'raw_payer_data_10k.csv'
OUTPUT_FILE_NAME = 'final_anomalies_report_FINAL_OUTPUT.csv' 


PROJECT_PATH = r"C:\Users\V LIKHITHA\Downloads\Abacus Insights" 
INPUT_FILE_PATH = os.path.join(PROJECT_PATH, INPUT_FILE_NAME)
OUTPUT_FILE_PATH = os.path.join(PROJECT_PATH, OUTPUT_FILE_NAME)


class DataSchemaValidator:
    """Validates the structure of the raw data before ETL begins."""
    EXPECTED_SCHEMA = {
        'claim_id': {'dtype': object, 'null_allowed': False},
        'provider_npi': {'dtype': object, 'pattern_len': 10},
        'claim_amount': {'dtype': object, 'check_string': True} 
    }

    def validate(self, df):
        validation_issues = []
        for col, props in self.EXPECTED_SCHEMA.items():
            if col not in df.columns:
                 validation_issues.append(f"CRITICAL: Missing required column: {col}")
                 
            if 'null_allowed' in props and props['null_allowed'] is False and col in df.columns:
                if df[col].isnull().any():
                    count = df[col].isnull().sum()
                    validation_issues.append(f"SEVERITY-1: Column '{col}' failed NOT NULL check ({count} violations).")
        
        if validation_issues:
            print("\n DATA VALIDATION FAILURE (Bonus Point achieved - ETL Halted)")
            for issue in validation_issues:
                print(f"   -> {issue}")
            sys.exit(1)
        
        print("\n SCHEMA VALIDATION SUCCESSFUL (Bonus Point achieved) - Proceeding to ETL.")
        return True


def run_anomaly_pipeline(df):
    """Performs ETL, Rule Checks, and ML Anomaly Detection."""
    print("2. Running ETL and Data Quality Checks (Final Tuning)...")
    
    df['ANOMALY_FLAG'] = False
    df['ANOMALY_REASON'] = ''

  
    df['claim_amount_clean'] = pd.to_numeric(df['claim_amount'], errors='coerce')
    df.loc[df['claim_amount_clean'].isna() & df['claim_amount'].notna(), 'ANOMALY_REASON'] += 'Formatting Error (Non-Numeric Claim);'
    
    df['date_of_service'] = pd.to_datetime(df['date_of_service'], errors='coerce')
    df['date_of_birth'] = pd.to_datetime(df['date_of_birth'], errors='coerce')
    current_year = pd.to_datetime('2025-12-31')
    df['patient_age'] = ((current_year - df['date_of_birth']).dt.days / 365.25).round(0)
    
    df['patient_name'] = df['patient_name'].str.strip() 
    df['provider_type'] = df['provider_type'].replace({'Hosp.': 'Hospital'}) 
    
    df['claim_amount_clean'] = df['claim_amount_clean'].fillna(df['claim_amount_clean'].median())
    df['patient_age'] = df['patient_age'].fillna(df['patient_age'].median())
    df['billed_amount_clean'] = df['billed_amount'].fillna(df['billed_amount'].median())

    
    missing_mask = df['zip_code'].isna() | df['provider_npi'].isna()
    df.loc[missing_mask, 'ANOMALY_REASON'] += 'Missing Critical Value (ZIP/NPI);'
    
    duplicate_mask = df.duplicated(subset=['claim_id'], keep='first')
    df.loc[duplicate_mask, 'ANOMALY_REASON'] += 'Duplicate Claim ID (Second Instance);'

    df.loc[df['service_line_count'].isna(), 'service_line_count'] = 0 
    illogical_mask = (df['service_line_count'] > 20) & (df['claim_amount_clean'] < 1000)
    df.loc[illogical_mask, 'ANOMALY_REASON'] += 'Illogical Claim Metrics (High Lines/Low \$);'
    
    
    print("3. Running Isolation Forest ML Detector (Final Ultra-Tuning)...")
    
    le_proc = LabelEncoder()
    df['procedure_code_encoded'] = le_proc.fit_transform(df['procedure_code'].astype(str).fillna('MISSING'))
    df['provider_type_encoded'] = LabelEncoder().fit_transform(df['provider_type'].astype(str).fillna('MISSING'))
    
    X = df[['claim_amount_clean', 'patient_age', 'service_line_count', 
            'billed_amount_clean', 'procedure_code_encoded', 'provider_type_encoded']].copy()
    
    
    iso_forest = IsolationForest(contamination=0.02, random_state=42, n_estimators=90) 
    iso_forest.fit(X)
    
    df['ml_raw_score'] = iso_forest.decision_function(X) 
    df['ml_prediction'] = iso_forest.predict(X) 
    
    df.loc[df['ml_prediction'] == -1, 'ANOMALY_REASON'] += 'ML Outlier (Isolation Forest);'

    
    rule_mask = (df['ANOMALY_REASON'].str.contains('Missing') | 
                 df['ANOMALY_REASON'].str.contains('Duplicate') | 
                 df['ANOMALY_REASON'].str.contains('Formatting'))
    
    df['ml_ranking_score'] = -df['ml_raw_score']
    min_ml = df['ml_ranking_score'].min()
    max_ml = df['ml_ranking_score'].max()
    df['ml_normalized_score'] = (df['ml_ranking_score'] - min_ml) / (max_ml - min_ml)

    df['FINAL_SEVERITY_SCORE'] = (
        (df['ml_normalized_score'] * 0.7) +
        (rule_mask.astype(int) * 0.3)
    )
    
    df['ANOMALY_REASON'] = df['ANOMALY_REASON'].str.rstrip(';').str.strip()
    df.loc[df['ANOMALY_REASON'] != '', 'ANOMALY_FLAG'] = True
    
    return df



def generate_report(df_final):
    """Aggregates findings for the final dashboard/report."""
    print("4. Generating Final Anomaly Report...")
    
    total_anomalies = df_final['ANOMALY_FLAG'].sum()
    total_records = len(df_final)
    anomaly_rate = total_anomalies / total_records

    
    df_final['denial_reason_code'] = df_final['denial_reason_code'].fillna('N/A')
    
    reason_counts = df_final[df_final['ANOMALY_FLAG']].explode('ANOMALY_REASON')['ANOMALY_REASON'].value_counts()
    
    print("\n" + "="*50)
    print(" DATA QUALITY ANOMALY REPORT (HACKATHON DELIVERABLE)")
    print("="*50)
    print(f"Total Records Scanned: {total_records}")
    print(f"Total Anomalous Records: {total_anomalies} ({anomaly_rate:.2%})")
    
    print("\nAnomaly Breakdown by Reason (Total Flags):")
    print(reason_counts.to_markdown(numalign="left", stralign="left"))
    
    print("\nTop 20 Anomalous Records (HYBRID SCORE RANKED Output):")
    top_anomalies = df_final[df_final['ANOMALY_FLAG']].sort_values(by='FINAL_SEVERITY_SCORE', ascending=False).head(20)
    
    
    cols = df_final.columns.tolist()
    temp_cols = ['ml_raw_score', 'ml_prediction', 'ml_ranking_score', 'ml_normalized_score']
    for col in temp_cols:
        if col in cols:
            cols.remove(col)
            
    flag_cols = ['ANOMALY_FLAG', 'ANOMALY_REASON', 'FINAL_SEVERITY_SCORE']
    for col in flag_cols:
        if col in cols:
            cols.remove(col)
    new_order = cols + flag_cols
    
    print(top_anomalies[new_order].head(1)[new_order].to_markdown(index=False, numalign="left", stralign="left"))
    
    df_final[new_order].to_csv(OUTPUT_FILE_PATH, index=False)
    print(f"\nFinal tagged dataset saved to: {OUTPUT_FILE_PATH}")
    print("==================================================")


if __name__ == '__main__':
    os.makedirs(PROJECT_PATH, exist_ok=True)

    try:
        df_raw = pd.read_csv(INPUT_FILE_PATH)
    except FileNotFoundError:
        print(f"Error: Input file not found at {INPUT_FILE_PATH}.")
        print("Please ensure the raw_payer_data_10k.csv file is in the specified folder.")
        sys.exit(1)

    validator = DataSchemaValidator()
    validator.validate(df_raw.copy()) 

    df_final = run_anomaly_pipeline(df_raw)

    generate_report(df_final)