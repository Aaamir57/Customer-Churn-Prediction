from flask import Flask, json, request, jsonify
from joblib import load
import pandas as pd 
from flask_cors import CORS, cross_origin
import os
app = Flask(__name__)
# 2. LOAD SAVED MODEL
# ================================

MODEL_PATH = os.path.join("..", "ml_model", "best_churn_model_grid.pkl")
model = load(MODEL_PATH)


app = Flask(__name__)
cors = CORS(app)
app.config['CORS_HEADERS'] = 'Content-Type'
@cross_origin()
@app.route('/predict', methods=['GET', 'POST'])
def predict_churn():
    if request.method == 'GET':
        # GET request → simple message
        return "Hello! This is the Customer Churn Prediction API. Send POST request with customer data to get prediction."

    elif request.method == 'POST':
        # POST request → prediction
        try:
            data = request.json  # Expecting JSON
            if not data:
                return jsonify({"error": "No input data provided"}), 400
            
            # If multiple customers sent as list, convert to DataFrame
            if isinstance(data, list):
                df = pd.DataFrame(data)
            else:
                df = pd.DataFrame([data])
            
            # Predict
            prediction = model.predict(df)
            probability = model.predict_proba(df)
            
            results = []
            for i in range(len(df)):
                churn_pred = "Churn" if prediction[i]==1 else "No Churn"
                churn_prob = round(float(probability[i][1])*100, 2)  # convert to Python float
                risk = "⚠️ High-risk customer → retention action needed" if churn_prob > 60 else "✅ Low churn risk"
                
                results.append({
                    "prediction": churn_pred,
                    "churn_probability_percent": churn_prob,
                    "risk": risk
                })
            
            return jsonify(results)
        
        except Exception as e:
            return jsonify({"error": str(e)}), 500

@app.route('/')
def basic():
    return "this is my home page"





if __name__ == '__main__':
    app.run(debug = True)