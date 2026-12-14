app_code = """
from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load the saved model and scaler
model = joblib.load('logistic_regression_model.joblib')
scaler = joblib.load('scaler.joblib')

# We need the list of features exactly as they were structured during model training (including One-Hot Encodings)
# We'll define a list of expected feature names in order
# These columns correspond directly to the X matrix we used for training
FEATURE_COLUMNS = [
    'calories', 'protein_g', 'carbs_g', 'fat_g', 'fiber_g', 'sugar_g',
    'sodium_mg', 'cholesterol_mg', 'serving_size_g', 'prep_time_min',
    'cook_time_min', 'rating',
    'cuisine_Indian', 'cuisine_Italian', 'cuisine_Japanese', 'cuisine_Mexican', 'cuisine_Thai',
    'meal_type_Lunch', 'meal_type_Snack',
    'diet_type_Keto', 'diet_type_Low-carb', 'diet_type_Paleo', 'diet_type_Vegan', 'diet_type_Vegetarian',
    'cooking_method_Boiled', 'cooking_method_Baked', 'cooking_method_Fried',
    'cooking_method_Grilled', 'cooking_method_Raw', 'cooking_method_Roasted',
    'cooking_method_Sauted', 'cooking_method_Steamed', 'cooking_method_Stir-fried'
]

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get the JSON input data
        data = request.get_json(force=True)
        
        # Create a DataFrame from the input data
        input_df = pd.DataFrame([data])
        
        # One-hot encode the categorical features
        input_df_encoded = pd.get_dummies(input_df, drop_first=True)
        
        # Align the columns to match what the model was trained on
        # Missing columns will be filled with 0, and extra columns will be dropped
        input_df_aligned = input_df_encoded.reindex(columns=FEATURE_COLUMNS, fill_value=0)
        
        # Scale features using the loaded scaler
        scaled_features = scaler.transform(input_df_aligned)
        
        # Make prediction
        prediction = model.predict(scaled_features)[0]
        probability = model.predict_proba(scaled_features)[0][1]
        
        # Prepare and return response
        response = {
            'prediction': int(prediction),
            'is_healthy': bool(prediction == 1),
            'healthy_probability': float(probability)
        }
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
"""

with open('app.py', 'w') as f:
    f.write(app_code)

print("Flask API script saved successfully as 'app.py'")
