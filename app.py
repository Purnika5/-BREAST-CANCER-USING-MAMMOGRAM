from flask import Flask, request, jsonify
import numpy as np
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import load_model
import tensorflow as tf
import logging

app = Flask(__name__)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load the trained model
model = load_model('breast_cancer_model.h5')

# Load scaler (assuming it's saved or recreate from training data)
# For simplicity, we'll recreate the scaler here; in production, save and load it
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
scaler = StandardScaler()
scaler.fit(data.data)  # Fit on full data for consistency

@app.route('/')
def home():
    return "Breast Cancer Prediction API. Use /predict endpoint with 30 features."

@app.route('/welcome', methods=['GET'])
def welcome():
    logger.info(f"Request received: {request.method} {request.path}")
    return jsonify({'message': 'Welcome to the Flask API Service!'})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data
        data = request.get_json()
        if not data or 'features' not in data:
            return jsonify({'error': 'Missing "features" key in JSON payload'}), 400

        features = data['features']  # Expect list of 30 floats

        if not isinstance(features, list):
            return jsonify({'error': 'Features must be a list'}), 400

        if len(features) != 30:
            return jsonify({'error': 'Exactly 30 features required'}), 400

        # Validate all features are numeric
        try:
            features = [float(f) for f in features]
        except ValueError:
            return jsonify({'error': 'All features must be numeric'}), 400

        # Preprocess
        features_scaled = scaler.transform([features])
        X_img = np.zeros((1, 6, 5, 3))
        for i in range(3):
            X_img[0,:,:,i] = features_scaled[:, :30].reshape(6,5)
        X_img_resized = tf.image.resize(X_img, [224,224]).numpy()

        # Predict
        pred = model.predict(X_img_resized)[0]
        prediction = 'Benign' if np.argmax(pred) == 1 else 'Malignant'
        confidence = float(np.max(pred))

        return jsonify({
            'prediction': prediction,
            'confidence': confidence,
            'probabilities': pred.tolist()
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
