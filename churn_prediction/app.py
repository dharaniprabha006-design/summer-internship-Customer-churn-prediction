from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from datetime import datetime
import pandas as pd
import numpy as np
import joblib
import os
import mysql.connector
from mysql.connector import Error
from config import config
from train_model import ChurnModelTrainer

# Initialize Flask app
app = Flask(__name__)
app.config.from_object(config['default'])

# Database initialization
db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Please log in to access this page.'

# Models
class User(UserMixin, db.Model):
    __tablename__ = 'users'
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.TIMESTAMP, default=datetime.utcnow)

class Customer(db.Model):
    __tablename__ = 'customers'
    id = db.Column(db.Integer, primary_key=True)
    # Removed customer_id - not needed
    customer_name = db.Column(db.String(100), nullable=False)
    gender = db.Column(db.String(10))
    senior_citizen = db.Column(db.String(5))
    partner = db.Column(db.String(5))
    dependents = db.Column(db.String(5))
    tenure = db.Column(db.Integer)
    phone_service = db.Column(db.String(5))
    multiple_lines = db.Column(db.String(20))
    internet_service = db.Column(db.String(30))
    online_security = db.Column(db.String(30))
    online_backup = db.Column(db.String(30))
    device_protection = db.Column(db.String(30))
    tech_support = db.Column(db.String(30))
    streaming_tv = db.Column(db.String(30))
    streaming_movies = db.Column(db.String(30))
    contract_type = db.Column(db.String(30))
    paperless_billing = db.Column(db.String(5))
    payment_method = db.Column(db.String(50))
    monthly_charges = db.Column(db.Numeric(10,2))
    total_charges = db.Column(db.Numeric(10,2))
    churn_prediction = db.Column(db.Boolean)
    churn_probability = db.Column(db.Numeric(5,2))
    churn_reason = db.Column(db.String(200))
    prediction_date = db.Column(db.TIMESTAMP, default=datetime.utcnow)
    created_at = db.Column(db.TIMESTAMP, default=datetime.utcnow)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Model Predictor
class ChurnPredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.label_encoders = {}
        self.feature_columns = []
        self.is_loaded = False
        self.trainer = ChurnModelTrainer()
    
    def load_model(self):
        """Load the trained model"""
        try:
            if os.path.exists('model/churn_model.pkl'):
                model_data = joblib.load('model/churn_model.pkl')
                self.model = model_data['model']
                self.scaler = model_data['scaler']
                self.label_encoders = model_data['label_encoders']
                self.feature_columns = model_data['feature_columns']
                self.is_loaded = True
                print("✅ Model loaded successfully")
                return True
            else:
                print("⚠️ Model not found. Training new model...")
                self.trainer.train()
                self.load_model()
                return True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    
    def preprocess_input(self, customer_data):
        """Preprocess input data for prediction"""
        df = pd.DataFrame([customer_data])
        
        # Create derived features
        df['AvgMonthlyCharge'] = df['TotalCharges'] / (df['Tenure'] + 1)
        
        # Create tenure groups
        df['TenureGroup'] = pd.cut(df['Tenure'], 
                                   bins=[-1, 12, 24, 48, 100], 
                                   labels=['0-12', '13-24', '25-48', '49+'])
        
        # Create monthly charges groups
        df['MonthlyChargesGroup'] = pd.cut(df['MonthlyCharges'], 
                                           bins=[-1, 30, 60, 90, 200], 
                                           labels=['Low', 'Medium', 'High', 'Very High'])
        
        # Create high risk feature
        df['HighRisk'] = ((df['Tenure'] < 12) & (df['ContractType'] == 'Month-to-month')).astype(int)
        
        # Encode categorical variables
        for col, le in self.label_encoders.items():
            if col in df.columns:
                df[col] = df[col].astype(str)
                # Handle unknown categories
                if col in le.classes_:
                    df[col] = df[col].map(lambda x: x if x in le.classes_ else le.classes_[0])
                    df[col] = le.transform(df[col])
                else:
                    df[col] = 0
            else:
                df[col] = 0
        
        # Ensure all feature columns exist
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0
        
        X = df[self.feature_columns]
        X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def predict(self, customer_data):
        """Make prediction"""
        if not self.is_loaded:
            self.load_model()
        
        if not self.is_loaded:
            return False, 0.0
        
        try:
            X = self.preprocess_input(customer_data)
            prediction = self.model.predict(X)[0]
            probability = self.model.predict_proba(X)[0][1]
            return bool(prediction), float(probability)
        except Exception as e:
            print(f"❌ Prediction error: {e}")
            return False, 0.0

# Initialize predictor
predictor = ChurnPredictor()
predictor.load_model()

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username=username).first()
        
        if user and user.password == password:
            login_user(user)
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'danger')
    
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    # Get statistics
    customers = Customer.query.all()
    total = len(customers)
    churned = sum(1 for c in customers if c.churn_prediction)
    non_churned = total - churned
    
    # Get churn reasons
    churn_reasons = {}
    for customer in customers:
        if customer.churn_prediction and customer.churn_reason:
            churn_reasons[customer.churn_reason] = churn_reasons.get(customer.churn_reason, 0) + 1
    
    stats = {
        'total': total,
        'churned': churned,
        'non_churned': non_churned,
        'churn_rate': (churned / total * 100) if total > 0 else 0,
        'churn_reasons': churn_reasons
    }
    
    return render_template('dashboard.html', stats=stats, customers=customers)

@app.route('/customer_form', methods=['GET', 'POST'])
@login_required
def customer_form():
    if request.method == 'POST':
        try:
            # Get form data
            customer_data = {
                'customer_name': request.form['customer_name'],
                'gender': request.form['gender'],
                'senior_citizen': request.form['senior_citizen'],
                'partner': request.form['partner'],
                'dependents': request.form['dependents'],
                'tenure': int(request.form['tenure']),
                'phone_service': request.form['phone_service'],
                'multiple_lines': request.form['multiple_lines'],
                'internet_service': request.form['internet_service'],
                'online_security': request.form['online_security'],
                'online_backup': request.form['online_backup'],
                'device_protection': request.form['device_protection'],
                'tech_support': request.form['tech_support'],
                'streaming_tv': request.form['streaming_tv'],
                'streaming_movies': request.form['streaming_movies'],
                'contract_type': request.form['contract_type'],
                'paperless_billing': request.form['paperless_billing'],
                'payment_method': request.form['payment_method'],
                'monthly_charges': float(request.form['monthly_charges']),
                'total_charges': float(request.form['total_charges'])
            }
            
            # Create customer object (without customer_id)
            customer = Customer(
                customer_name=customer_data['customer_name'],
                gender=customer_data['gender'],
                senior_citizen=customer_data['senior_citizen'],
                partner=customer_data['partner'],
                dependents=customer_data['dependents'],
                tenure=customer_data['tenure'],
                phone_service=customer_data['phone_service'],
                multiple_lines=customer_data['multiple_lines'],
                internet_service=customer_data['internet_service'],
                online_security=customer_data['online_security'],
                online_backup=customer_data['online_backup'],
                device_protection=customer_data['device_protection'],
                tech_support=customer_data['tech_support'],
                streaming_tv=customer_data['streaming_tv'],
                streaming_movies=customer_data['streaming_movies'],
                contract_type=customer_data['contract_type'],
                paperless_billing=customer_data['paperless_billing'],
                payment_method=customer_data['payment_method'],
                monthly_charges=customer_data['monthly_charges'],
                total_charges=customer_data['total_charges']
            )
            db.session.add(customer)
            db.session.commit()
            
            # Prepare prediction data
            prediction_data = {
                'Gender': customer_data['gender'],
                'SeniorCitizen': customer_data['senior_citizen'],
                'Partner': customer_data['partner'],
                'Dependents': customer_data['dependents'],
                'Tenure': customer_data['tenure'],
                'PhoneService': customer_data['phone_service'],
                'MultipleLines': customer_data['multiple_lines'],
                'InternetService': customer_data['internet_service'],
                'OnlineSecurity': customer_data['online_security'],
                'OnlineBackup': customer_data['online_backup'],
                'DeviceProtection': customer_data['device_protection'],
                'TechSupport': customer_data['tech_support'],
                'StreamingTV': customer_data['streaming_tv'],
                'StreamingMovies': customer_data['streaming_movies'],
                'ContractType': customer_data['contract_type'],
                'PaperlessBilling': customer_data['paperless_billing'],
                'PaymentMethod': customer_data['payment_method'],
                'MonthlyCharges': customer_data['monthly_charges'],
                'TotalCharges': customer_data['total_charges']
            }
            
            # Make prediction
            prediction, probability = predictor.predict(prediction_data)
            
            # Update customer with prediction
            customer.churn_prediction = prediction
            customer.churn_probability = probability * 100
            
            # Get churn reason (simplified)
            if prediction:
                churn_reasons = [
                    'Competitor made better offer',
                    'Price too high',
                    'Service dissatisfaction',
                    'Product dissatisfaction',
                    'Moved',
                    "Don't know"
                ]
                customer.churn_reason = np.random.choice(churn_reasons)
            
            db.session.commit()
            
            return render_template('prediction_result.html', 
                                 customer=customer,
                                 prediction=prediction,
                                 probability=probability * 100)
        except Exception as e:
            db.session.rollback()
            flash(f'Error: {str(e)}', 'danger')
            return redirect(url_for('customer_form'))
    
    return render_template('customer_form.html')

@app.route('/history')
@login_required
def history():
    customers = Customer.query.order_by(Customer.prediction_date.desc()).all()
    return render_template('history.html', customers=customers)

@app.route('/api/stats')
@login_required
def api_stats():
    customers = Customer.query.all()
    total = len(customers)
    churned = sum(1 for c in customers if c.churn_prediction)
    non_churned = total - churned
    
    return jsonify({
        'total': total,
        'churned': churned,
        'non_churned': non_churned,
        'churn_rate': (churned / total * 100) if total > 0 else 0
    })

@app.route('/api/predict', methods=['POST'])
@login_required
def api_predict():
    try:
        data = request.json
        prediction, probability = predictor.predict(data)
        return jsonify({
            'prediction': prediction,
            'probability': probability
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/test_db')
def test_db():
    try:
        from sqlalchemy import text
        db.session.execute(text('SELECT 1'))
        return jsonify({'status': 'success', 'message': 'Database connected successfully!'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Database connection failed: {str(e)}'})

# Create tables
with app.app_context():
    db.create_all()
    
    # Create admin user if not exists
    if not User.query.filter_by(username='admin').first():
        admin = User(username='admin', password='admin123')
        db.session.add(admin)
        db.session.commit()
        print("✅ Default admin user created")

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)