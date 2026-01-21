from flask import Flask, render_to_view, request, render_template
import pandas as pd
import pickle
import os

app = Flask(__name__)

# Load the pickle model
model_path = os.path.join('model', 'house_price_model.pkl')
with open(model_path, 'rb') as f:
    model = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Collect inputs from the form
    features = [float(x) for x in request.form.values()]
    final_features = pd.DataFrame([features], columns=['OverallQual', 'GrLivArea', 'GarageCars', 'TotalBsmtSF', 'FullBath', 'YearBuilt'])
    
    prediction = model.predict(final_features)[0]
    output = round(prediction, 2)

    return render_template('index.html', prediction_text=f'Estimated House Price: ${output:,}')

if __name__ == "__main__":
    app.run(debug=True)