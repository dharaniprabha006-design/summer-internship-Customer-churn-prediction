import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

class ChurnModelTrainer:
    def __init__(self, data_path='data/Telco_customer_churn.xlsx'):
        self.data_path = data_path
        self.model = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def load_data(self):
        """Load and preprocess the dataset"""
        print("📊 Loading data...")
        df = pd.read_excel(self.data_path, sheet_name='Telco_Churn')
        print(f"✅ Loaded {len(df)} records")
        print(f"📋 Columns: {df.columns.tolist()[:10]}...")
        return df
    
    def preprocess_data(self, df):
        """Preprocess the dataset"""
        print("🔄 Preprocessing data...")
        
        # Create a copy
        data = df.copy()
        
        # Print column names for debugging
        print("📋 Available columns:")
        print(data.columns.tolist())
        
        # Map actual column names to standard names
        column_mapping = {
            'CustomerID': 'CustomerID',
            'Gender': 'Gender',
            'Senior Citizen': 'SeniorCitizen',
            'Partner': 'Partner',
            'Dependents': 'Dependents',
            'Tenure Months': 'Tenure',  # Note: space in column name
            'Phone Service': 'PhoneService',
            'Multiple Lines': 'MultipleLines',
            'Internet Service': 'InternetService',
            'Online Security': 'OnlineSecurity',
            'Online Backup': 'OnlineBackup',
            'Device Protection': 'DeviceProtection',
            'Tech Support': 'TechSupport',
            'Streaming TV': 'StreamingTV',
            'Streaming Movies': 'StreamingMovies',
            'Contract': 'ContractType',  # Changed from ContractType
            'Paperless Billing': 'PaperlessBilling',
            'Payment Method': 'PaymentMethod',
            'Monthly Charges': 'MonthlyCharges',
            'Total Charges': 'TotalCharges',
            'Churn Label': 'ChurnLabel',
            'Churn Value': 'ChurnValue',
            'Churn Reason': 'ChurnReason'
        }
        
        # Rename columns
        data = data.rename(columns=column_mapping)
        
        # Drop unnecessary columns
        columns_to_drop = ['CustomerID', 'Count', 'Country', 'State', 'City', 'Zip Code', 
                          'Lat Long', 'Latitude', 'Longitude', 'Churn Label', 'Churn Score', 'CLTV']
        data = data.drop(columns=[col for col in columns_to_drop if col in data.columns], errors='ignore')
        
        # Handle Total Charges - convert to numeric
        data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
        data['TotalCharges'] = data['TotalCharges'].fillna(data['MonthlyCharges'])
        
        # Convert SeniorCitizen to string
        if 'SeniorCitizen' in data.columns:
            data['SeniorCitizen'] = data['SeniorCitizen'].map({0: 'No', 1: 'Yes'})
        
        # Fill missing values for internet services
        internet_services = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 
                           'StreamingTV', 'StreamingMovies']
        for service in internet_services:
            if service in data.columns:
                data[service] = data[service].fillna('No')
        
        # Create target variable
        data['Churn'] = data['ChurnValue'].map({1: 1, 0: 0})
        
        # Feature Engineering
        # Create tenure groups
        if 'Tenure' in data.columns:
            data['TenureGroup'] = pd.cut(data['Tenure'], 
                                         bins=[-1, 12, 24, 48, 100], 
                                         labels=['0-12', '13-24', '25-48', '49+'])
        
        # Create monthly charges groups
        if 'MonthlyCharges' in data.columns:
            data['MonthlyChargesGroup'] = pd.cut(data['MonthlyCharges'], 
                                                bins=[-1, 30, 60, 90, 200], 
                                                labels=['Low', 'Medium', 'High', 'Very High'])
        
        # Create interaction features
        if 'Tenure' in data.columns and 'TotalCharges' in data.columns:
            data['AvgMonthlyCharge'] = data['TotalCharges'] / (data['Tenure'] + 1)
        
        if 'Tenure' in data.columns and 'ContractType' in data.columns:
            data['HighRisk'] = ((data['Tenure'] < 12) & (data['ContractType'] == 'Month-to-month')).astype(int)
        
        print("✅ Data preprocessing complete")
        return data
    
    def encode_categorical(self, data):
        """Encode categorical variables"""
        print("🏷️ Encoding categorical variables...")
        
        categorical_columns = ['Gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService',
                              'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
                              'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
                              'ContractType', 'PaperlessBilling', 'PaymentMethod']
        
        # Add derived columns if they exist
        for col in ['TenureGroup', 'MonthlyChargesGroup']:
            if col in data.columns:
                categorical_columns.append(col)
        
        for col in categorical_columns:
            if col in data.columns:
                le = LabelEncoder()
                data[col] = data[col].astype(str)
                # Handle unknown values
                data[col] = data[col].fillna('Unknown')
                data[col] = le.fit_transform(data[col])
                self.label_encoders[col] = le
                print(f"  ✅ Encoded: {col}")
        
        return data
    
    def prepare_features(self, data):
        """Prepare features for training"""
        print("🔧 Preparing features...")
        
        # Feature columns - using actual column names from dataset
        self.feature_columns = ['Gender', 'SeniorCitizen', 'Partner', 'Dependents', 'Tenure',
                               'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
                               'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
                               'StreamingMovies', 'ContractType', 'PaperlessBilling', 'PaymentMethod',
                               'MonthlyCharges', 'TotalCharges']
        
        # Add derived features if they exist
        for col in ['AvgMonthlyCharge', 'TenureGroup', 'MonthlyChargesGroup', 'HighRisk']:
            if col in data.columns:
                self.feature_columns.append(col)
        
        # Ensure all feature columns exist
        for col in self.feature_columns:
            if col not in data.columns:
                data[col] = 0
                print(f"  ⚠️ Created missing column: {col}")
        
        X = data[self.feature_columns]
        y = data['Churn']
        
        print(f"✅ Features: {len(self.feature_columns)} columns")
        return X, y
    
    def train(self):
        """Train the model"""
        print("🚀 Starting model training...")
        print("=" * 50)
        
        # Load and preprocess data
        df = self.load_data()
        df = self.preprocess_data(df)
        df = self.encode_categorical(df)
        
        # Prepare features
        X, y = self.prepare_features(df)
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"📊 Training set: {len(self.X_train)} records")
        print(f"📊 Test set: {len(self.X_test)} records")
        
        # Scale features
        print("📐 Scaling features...")
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        # Train model - Using Random Forest for better performance
        print("🌲 Training Random Forest model...")
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        self.model.fit(self.X_train_scaled, self.y_train)
        
        # Evaluate model
        self.evaluate_model()
        
        # Save model
        self.save_model()
        
        return self.model
    
    def evaluate_model(self):
        """Evaluate the trained model"""
        print("📊 Evaluating model...")
        print("=" * 50)
        
        # Predictions
        y_pred = self.model.predict(self.X_test_scaled)
        y_proba = self.model.predict_proba(self.X_test_scaled)[:, 1]
        
        # Metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        print(f"✅ Model Accuracy: {accuracy:.4f}")
        print(f"✅ Accuracy: {accuracy * 100:.2f}%")
        
        # Classification Report
        print("\n📋 Classification Report:")
        print("-" * 50)
        print(classification_report(self.y_test, y_pred, target_names=['No Churn', 'Churn']))
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, y_pred)
        print("\n📊 Confusion Matrix:")
        print("-" * 50)
        print(f"True Negatives: {cm[0][0]}")
        print(f"False Positives: {cm[0][1]}")
        print(f"False Negatives: {cm[1][0]}")
        print(f"True Positives: {cm[1][1]}")
        
        # Feature Importance
        if hasattr(self.model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("\n📈 Top 10 Important Features:")
            print("-" * 50)
            for idx, row in feature_importance.head(10).iterrows():
                print(f"  {row['feature']}: {row['importance']:.4f}")
        
        print("=" * 50)
    
    def save_model(self):
        """Save the trained model"""
        os.makedirs('model', exist_ok=True)
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_columns': self.feature_columns
        }
        
        joblib.dump(model_data, 'model/churn_model.pkl')
        print("💾 Model saved to 'model/churn_model.pkl'")
        print("=" * 50)
    
    def load_model(self):
        """Load the trained model"""
        try:
            model_data = joblib.load('model/churn_model.pkl')
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.label_encoders = model_data['label_encoders']
            self.feature_columns = model_data['feature_columns']
            print("✅ Model loaded successfully")
            return True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False

if __name__ == "__main__":
    print("=" * 50)
    print("🔮 CHURN PREDICTION MODEL TRAINING")
    print("=" * 50)
    print()
    
    trainer = ChurnModelTrainer()
    
    # Check if data file exists
    if not os.path.exists('data/Telco_customer_churn.xlsx'):
        print("⚠️ Data file not found!")
        print("Please place 'Telco_customer_churn.xlsx' in the 'data/' folder")
        print("Creating data folder...")
        os.makedirs('data', exist_ok=True)
        print("❌ Please copy your Excel file to: data/Telco_customer_churn.xlsx")
    else:
        trainer.train()
        print()
        print("✅ Training complete! You can now run: python app.py")