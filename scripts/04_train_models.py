import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, mean_absolute_error, mean_squared_error
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def train_models():
    """
    Trains and evaluates the readmission classifier and length of stay regressor.
    """
    # Load the data
    df = pd.read_csv("data/processed/featured_data.csv")

    # Define features and targets
    X = df.drop(columns=['readmitted_30d', 'time_in_hospital'])
    y_readmission = df['readmitted_30d']
    y_los = df['time_in_hospital']

    # Identify categorical and numerical features
    categorical_features = X.select_dtypes(include=['object']).columns
    numerical_features = X.select_dtypes(include=np.number).columns

    # Create preprocessing pipelines for numerical and categorical features
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])

    # Split data for classification task
    X_train, X_test, y_readmission_train, y_readmission_test = train_test_split(
        X, y_readmission, test_size=0.2, random_state=42, stratify=y_readmission
    )

    # Split data for regression task (can use the same X_train, X_test)
    y_los_train = y_los[X_train.index]
    y_los_test = y_los[X_test.index]
    
    # --- Task 1: Readmission Classification ---
    print("--- Training Readmission Classifier ---")
    xgb_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('classifier', xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss'))])
    
    xgb_pipeline.fit(X_train, y_readmission_train)
    y_pred_readmission = xgb_pipeline.predict(X_test)
    y_pred_proba_readmission = xgb_pipeline.predict_proba(X_test)[:, 1]

    print("Classification Report:\n", classification_report(y_readmission_test, y_pred_readmission))
    print("AUC-ROC Score:", roc_auc_score(y_readmission_test, y_pred_proba_readmission))
    
    # Confusion Matrix
    cm = confusion_matrix(y_readmission_test, y_pred_readmission)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig('models/confusion_matrix.png')
    print("Confusion matrix saved to models/confusion_matrix.png")

    # Save the model
    joblib.dump(xgb_pipeline, 'models/readmission_classifier.pkl')
    print("Readmission classifier saved to models/readmission_classifier.pkl")

    # --- Task 2: Length of Stay Regression ---
    print("\n--- Training Length of Stay Regressor ---")
    rf_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                  ('regressor', RandomForestRegressor(random_state=42))])
    
    rf_pipeline.fit(X_train, y_los_train)
    y_pred_los = rf_pipeline.predict(X_test)

    print("MAE:", mean_absolute_error(y_los_test, y_pred_los))
    print("MSE:", mean_squared_error(y_los_test, y_pred_los))
    print("RMSE:", np.sqrt(mean_squared_error(y_los_test, y_pred_los)))

    # Save the model
    joblib.dump(rf_pipeline, 'models/los_regressor.pkl')
    print("Length of stay regressor saved to models/los_regressor.pkl")

if __name__ == "__main__":
    train_models()
