# Breast Cancer CNN Prediction API

A complete machine learning project for breast cancer detection using MobileNetV2 CNN with hyperparameter tuning and Flask API deployment.

## Features

- **Modular Architecture**: Separated data processing, model building, training, and evaluation
- **Hyperparameter Tuning**: Automated optimization using Keras Tuner
- **Comprehensive Evaluation**: Confusion matrix, classification report, ROC-AUC, precision-recall curves
- **Model Persistence**: Save and load trained models
- **Flask API**: RESTful API for predictions
- **CPU-Friendly**: Optimized for CPU inference

## Project Structure

```
├── utils.py               # All utilities: data loading, preprocessing, model building, training, hyperparameter tuning, evaluation, plots
├── breast_cancer_cnn.py   # Main script with training and Flask API
├── requirements.txt       # Dependencies
└── README.md             # This file
```

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training and Evaluation

Run the main script to train the model with hyperparameter tuning:

```bash
python breast_cancer_cnn.py
```

This will:
- Load and preprocess the breast cancer dataset
- Perform hyperparameter tuning
- Train the best model
- Generate evaluation metrics and plots
- Save the model

### API Deployment

Start the Flask API server:

```bash
python app.py
```

The API will be available at `http://localhost:5000`

#### API Endpoints

- `GET /`: Home page with usage instructions
- `POST /predict`: Make predictions

#### Prediction Request

Send a POST request to `/predict` with JSON data containing 30 features:

```json
{
  "features": [14.127, 19.26, 90.2, 548.3, 0.10555, 0.15165, 0.1353, 0.07791, 0.1779, 0.06592, 0.4268, 0.676, 3.133, 25.53, 0.006364, 0.02218, 0.02741, 0.01033, 0.02063, 0.00328, 16.35, 25.25, 108.4, 706.0, 0.1279, 0.2561, 0.2625, 0.1289, 0.2639, 0.07748]
}
```

#### Response

```json
{
  "prediction": "Benign",
  "confidence": 0.9876,
  "probabilities": [0.0124, 0.9876]
}
```

## Model Details

- **Base Model**: MobileNetV2 (pre-trained on ImageNet)
- **Input Processing**: 30 features reshaped to 224x224x3 images
- **Hyperparameters Tuned**:
  - Dense layer units (64-256)
  - Learning rate (0.0001, 0.001, 0.01)
- **Performance**: ~88% validation accuracy after tuning

## Dataset

Uses the Breast Cancer Wisconsin (Diagnostic) dataset from scikit-learn:
- 569 samples
- 30 features
- Binary classification (Malignant/Benign)

## Dependencies

- numpy
- matplotlib
- scikit-learn
- tensorflow
- keras-tuner
- flask

## License

MIT License
