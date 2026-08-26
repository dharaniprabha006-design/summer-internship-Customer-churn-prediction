# Customer Churn Prediction System Using Machine Learning

## 1. Project Overview

**Customer Churn Prediction System** is a Machine Learning-based web application developed to predict whether a customer is likely to leave a subscription-based service. The system analyzes customer information and uses a **Random Forest Classifier** to generate a churn prediction along with the probability of churn.

The primary goal of this project is to help businesses identify high-risk customers in advance and take proactive measures to improve customer retention, reduce revenue loss, and support data-driven decision-making.

## 2. Problem Statement

Customer churn occurs when customers stop using a company's subscription-based service. Businesses may lose valuable customers without knowing the reasons behind their departure. This system addresses the problem by predicting customer churn in advance and identifying important factors that influence customer retention.

## 3. Objectives

* Predict whether a customer is likely to churn or remain with the service.
* Identify important factors influencing customer churn.
* Analyze historical customer behavior.
* Provide churn probability for individual customers.
* Help businesses improve customer retention and loyalty.
* Reduce customer and revenue loss.
* Support data-driven retention strategies.

## 4. Dataset

The project uses the **IBM Telco Customer Churn Dataset** containing **7,043 customer records** and **21 attributes**.

### Important Features

* Gender
* Senior Citizen
* Partner
* Dependents
* Tenure
* Internet Service
* Contract Type
* Payment Method
* Monthly Charges
* Total Charges

### Target Variable

**Churn:** Yes / No

## 5. Machine Learning Model

### Random Forest Classifier

The project uses the **Random Forest Classifier** for churn prediction.

Random Forest was selected because it:

* Provides good prediction accuracy.
* Handles large datasets.
* Reduces overfitting.
* Works with categorical and numerical data.
* Provides feature importance analysis.

### Model Configuration

* Number of Trees: **100**
* Maximum Depth: **10**
* Random State: **42**

## 6. Model Performance

The trained Random Forest model achieved an accuracy of **81.24%**.

### Feature Importance

| Feature          | Importance |
| ---------------- | ---------: |
| Contract Type    |        32% |
| Tenure           |        28% |
| Monthly Charges  |        15% |
| Internet Service |         8% |
| Total Charges    |         5% |

The system produces two major outputs:

* **Churn Prediction:** Yes / No
* **Churn Probability:** Percentage indicating the likelihood of churn.

## 7. System Workflow

```text
User/Admin Login
       ↓
Enter Customer Details
       ↓
Data Preprocessing
       ↓
Random Forest Model
       ↓
Churn Prediction
       ↓
Churn Probability
       ↓
Dashboard & Reports
       ↓
Prediction History
```

The overall application flow integrates the web interface, Flask backend, Machine Learning model, prediction result, and dashboard.

## 8. Technology Stack

### Frontend

* HTML
* CSS
* JavaScript

### Backend

* Python
* Flask

### Machine Learning

* Scikit-learn
* Pandas
* NumPy
* Joblib

### Database

* MySQL

### Visualization

* Chart.js

## 9. Key Features

### User Module

* User Login
* Customer Details Entry
* Churn Prediction
* Prediction Result
* Churn Probability
* Prediction History
* Dashboard

### Admin Module

* Admin Login
* User Management
* Customer Management
* Database Management
* Reports
* Analytics Dashboard

## 10. Machine Learning Integration

The Machine Learning model is trained and saved as a model file. During prediction, the trained model is loaded using Joblib. Customer details entered through the web form are processed and passed to the Random Forest model. The model then returns the churn result and probability, which are displayed on the dashboard.

```text
HTML Form
    ↓
Flask Backend
    ↓
Data Preprocessing
    ↓
Random Forest Model
    ↓
Prediction
    ↓
Churn Result & Probability
    ↓
Dashboard
```

## 11. Expected Outcomes

The system is designed to:

* Predict customer churn accurately.
* Display churn probability.
* Identify customers at risk of leaving.
* Improve customer retention.
* Reduce potential revenue loss.
* Provide a user-friendly web interface.
* Provide dashboard-based analytics.
* Store prediction history.
* Support business decision-making.

## 12. Example Predictions

The system can identify patterns such as:

* **Month-to-month contract + high charges → Higher churn risk**
* **Two-year contract + long tenure → Lower churn risk**
* **Low tenure → Higher churn risk**
* **Long tenure → Lower churn risk**

These examples demonstrate how customer attributes can influence the model's churn prediction.

## 13. Future Enhancements

### Short-Term

* Email Notifications
* Interactive Dashboard
* Customer Reports

### Long-Term

* Mobile Application
* Deep Learning Models
* Cloud Deployment
* AI-Based Retention Strategies

## 14. Conclusion

The **Customer Churn Prediction System** provides a Machine Learning-based approach to identify customers who are likely to leave a service. By combining the Random Forest model with a web-based interface, dashboard, prediction history, and administrative features, the system provides useful predictive insights that can support customer retention and business decision-making.

**Project Type:** Machine Learning-Based Web Application
**Algorithm:** Random Forest Classifier
**Dataset:** IBM Telco Customer Churn Dataset
**Dataset Size:** 7,043 Customers
**Model Accuracy:** 81.24%
