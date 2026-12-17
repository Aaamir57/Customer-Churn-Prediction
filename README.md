# Customer Churn Prediction

An end-to-end machine learning web application that predicts whether a telecom customer is likely to churn, using an **XGBoost** classification pipeline served via a **Flask** REST API and a web form frontend.

---

## Project Structure

```text
Customer_Churn_Prediction/
├── backend/
│   └── app.py                                   # Flask REST API serving predictions
├── frontend/
│   └── index.html                               # Web UI form for submitting customer data
├── ml_model/
│   ├── ml_model.ipynb                           # EDA, preprocessing, GridSearchCV training & evaluation
│   ├── best_churn_model_grid.pkl                # Serialized best pipeline (joblib)
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv     # Telco Customer Churn dataset (7,043 rows)
└── README.md
```

---

## Machine Learning Pipeline

The model is trained in `ml_model/ml_model.ipynb` on the **Telco Customer Churn** dataset (`7,043` records, `21` columns):

1. **Data Cleaning**
   - Drops `customerID`.
   - Replaces blank `" "` entries in `TotalCharges` with `0.0` and casts to `float`.
   - Encodes target `Churn` (`Yes` → `1`, `No` → `0`).
2. **Preprocessing & Class Balancing**
   - Stratified 80/20 train-test split (`random_state=42`).
   - `ColumnTransformer`:
     - Numerical features (`SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`): `StandardScaler`
     - Categorical features: `OneHotEncoder(handle_unknown="ignore")`
   - `SMOTE(random_state=42)` inside an `imblearn` pipeline to handle class imbalance (~26.5% churn vs. ~73.5% non-churn).
3. **Model Selection & Evaluation**
   - 5-fold `GridSearchCV` optimizing `f1` across `LogisticRegression`, `RandomForestClassifier`, and `XGBClassifier`.
   - **Best Estimator:** `XGBClassifier` (`learning_rate=0.01`, `max_depth=5`, `n_estimators=200`)
   - **Best CV F1 Score:** `0.6395`
   - **Test Set Accuracy:** `77%` (`0.63` F1 for churn class, `0.83` F1 for non-churn class across `1,409` test samples).
   - Exported with `joblib` to `ml_model/best_churn_model_grid.pkl`.

---

## Tech Stack

- **ML & Data:** Python, pandas, NumPy, scikit-learn, imbalanced-learn (`imblearn`), XGBoost, joblib
- **Backend:** Flask, Flask-CORS
- **Frontend:** HTML, CSS, JavaScript (`fetch`)

---

## Getting Started

### 1. Prerequisites

Ensure Python 3.9+ is installed along with the required packages:

```bash
pip install flask flask-cors pandas numpy scikit-learn imbalanced-learn xgboost joblib
```

### 2. Start the Flask Backend

`backend/app.py` loads `../ml_model/best_churn_model_grid.pkl` using a relative path, so start the server from inside the `backend` directory:

```bash
cd backend
python app.py
```

The API will run at `http://127.0.0.1:5000`.

### 3. Open the Frontend

Open `frontend/index.html` in your browser, fill out the customer details, and click **Predict Churn** to see the predicted class, churn probability percentage, and risk status.

---

## API Reference

### `GET /`
Returns a basic home page message.

### `GET /predict`
Returns usage instructions for the prediction endpoint.

### `POST /predict`
Accepts either a single customer JSON object or a JSON array of customer objects containing the 19 input features (`gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`).

**Example Request:**

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 85.5,
  "TotalCharges": 1026.0
}
```

**Example Response:**

```json
[
  {
    "prediction": "Churn",
    "churn_probability_percent": 76.77,
    "risk": "⚠️ High-risk customer → retention action needed"
  }
]
```

*(Customers with churn probability > 60% are flagged as high risk; otherwise low churn risk.)*
