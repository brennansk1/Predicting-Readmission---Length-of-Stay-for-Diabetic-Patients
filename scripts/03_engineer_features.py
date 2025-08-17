import pandas as pd
import numpy as np

def engineer_features():
    """
    Engineers features for the cleaned dataset.
    """
    # Load the cleaned data
    df = pd.read_csv("data/processed/cleaned_data.csv")

    # 1. Create Classification Target (readmitted_30d)
    df['readmitted_30d'] = df['readmitted'].apply(lambda x: 1 if x == '<30' else 0)
    df.drop(columns=['readmitted'], inplace=True)

    # 2. Engineer Age Feature
    df['age'] = df['age'].apply(lambda x: int(x.strip('[]').split('-')[0]) + 5)

    # 3. Engineer Diagnosis Features (diag_1)
    def map_diag_to_group(diag_code):
        if isinstance(diag_code, str):
            if diag_code.startswith('250'):
                return 'Diabetes'
            if 'V' in diag_code or 'E' in diag_code:
                return 'Other'
        try:
            code = float(diag_code)
            if (code >= 390 and code <= 459) or code == 785:
                return 'Circulatory'
            if (code >= 460 and code <= 519) or code == 786:
                return 'Respiratory'
            if (code >= 520 and code <= 579) or code == 787:
                return 'Digestive'
            if (code >= 800 and code <= 999):
                return 'Injury'
            if (code >= 710 and code <= 739):
                return 'Musculoskeletal'
            if (code >= 140 and code <= 239):
                return 'Neoplasms'
        except (ValueError, TypeError):
            return 'Other'
        return 'Other'

    df['primary_diagnosis_group'] = df['diag_1'].apply(map_diag_to_group)

    # 4. Engineer Medication Features
    df['med_change'] = df['change'].apply(lambda x: 1 if x == 'Ch' else 0)
    
    med_cols = ['metformin', 'repaglinide', 'nateglinide', 'chlorpropamide', 'glimepiride', 'acetohexamide', 
                'glipizide', 'glyburide', 'tolbutamide', 'pioglitazone', 'rosiglitazone', 'acarbose', 'miglitol', 
                'troglitazone', 'tolazamide', 'examide', 'citoglipton', 'insulin', 'glyburide-metformin', 
                'glipizide-metformin', 'glimepiride-pioglitazone', 'metformin-rosiglitazone', 'metformin-pioglitazone']
    
    df['num_medications'] = df[med_cols].apply(lambda row: sum(row != 'No'), axis=1)

    # 5. Drop original columns
    df.drop(columns=['change', 'diag_1', 'diag_2', 'diag_3'], inplace=True)

    # Save the feature-engineered data
    df.to_csv("data/processed/featured_data.csv", index=False)
    print("Feature engineering complete. Featured data saved to data/processed/featured_data.csv")

if __name__ == "__main__":
    engineer_features()
