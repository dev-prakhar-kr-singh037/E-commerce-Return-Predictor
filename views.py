import pandas as pd
import numpy as np
import json
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 1. Mock Tabular Dataset simulating historical Amazon transactions
data = {
    'product_price': [1200.0, 450.0, 89.0, 2500.0, 310.0, 1500.0, 99.0, 4200.0, 150.0, 1800.0],
    'customer_past_return_rate': [0.12, 0.45, 0.02, 0.60, 0.10, 0.35, 0.05, 0.80, 0.15, 0.50],
    'product_rating': [4.5, 2.1, 4.8, 3.0, 4.2, 3.8, 4.9, 1.5, 4.0, 2.9],
    'is_returned': [0, 1, 0, 1, 0, 0, 0, 1, 0, 1]  # Target: 1 = Returned, 0 = Kept
}

df = pd.DataFrame(data)

# 2. Extract Features and Target
X = df[['product_price', 'customer_past_return_rate', 'product_rating']]
y = df['is_returned']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train the Random Forest Classifier
model = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42)
model.fit(X_train, y_train)
print("Django ML Service: Random Forest model trained successfully on startup!")


# 4. REST View Endpoint for Spring Boot to call
@csrf_exempt  # Disables CSRF protection so your Spring Boot server can communicate seamlessly
def predict_return(request):
    if request.method == 'POST':
        try:
            # Parse the incoming JSON body from Spring Boot
            req_data = json.loads(request.body)
            
            price = float(req_data.get('productPrice'))
            return_rate = float(req_data.get('customerPastReturnRate'))
            rating = float(req_data.get('productRating'))
            
            # Format data for Scikit-Learn prediction
            features = np.array([[price, return_rate, rating]])
            
            # Run model inference
            prediction = model.predict(features)[0]
            probabilities = model.predict_proba(features)[0]
            return_probability = probabilities[1]
            
            risk_label = "High Risk" if prediction == 1 else "Low Risk"
            
            # Return native Django JsonResponse
            return JsonResponse({
                'returnRisk': risk_label,
                'probability': round(float(return_probability), 2)
            })
            
        except (ValueError, TypeError, json.JSONDecodeError):
            return JsonResponse({'error': 'Invalid payload data formats'}, status=400)
            
    return JsonResponse({'error': 'Only POST method is allowed'}, status=405)