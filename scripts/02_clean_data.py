import pandas as pd
import numpy as np

def clean_data():
    """
    Cleans the raw diabetic data.
    """
    # Load the dataset
    df = pd.read_csv("data/raw/dataset_diabetes/diabetic_data.csv")
    
    # Replace '?' with NaN
    df.replace('?', np.nan, inplace=True)
    
    # Drop columns with too many missing values
    cols_to_drop = ['weight', 'payer_code', 'medical_specialty']
    df.drop(columns=cols_to_drop, inplace=True)
    
    # Drop identifier columns
    df.drop(columns=['encounter_id', 'patient_nbr'], inplace=True)
    
    # Filter out expired or hospice patients
    discharge_ids_to_filter = [11, 13, 14, 19, 20, 21]
    df = df[~df['discharge_disposition_id'].isin(discharge_ids_to_filter)]
    
    # Impute missing values in categorical columns
    cols_to_impute = ['race', 'diag_1', 'diag_2', 'diag_3']
    for col in cols_to_impute:
        df[col].fillna('Unknown', inplace=True)
        
    # Ensure numerical columns are numeric
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass

    # Save the cleaned data
    df.to_csv("data/processed/cleaned_data.csv", index=False)
    print("Data cleaning complete. Cleaned data saved to data/processed/cleaned_data.csv")

if __name__ == "__main__":
    clean_data()
