import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
import keras_tuner as kt
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve, mean_squared_error
import seaborn as sns

def load_and_preprocess_data():
    import os

    # Check if preprocessed data files exist
    data_files = ['X_train.npy', 'X_test.npy', 'y_train_cat.npy', 'y_test_cat.npy']
    if all(os.path.exists(f) for f in data_files):
        # Load preprocessed data from files
        X_train = np.load('X_train.npy')
        X_test = np.load('X_test.npy')
        y_train_cat = np.load('y_train_cat.npy')
        y_test_cat = np.load('y_test_cat.npy')
        print("Loaded preprocessed data from local files.")
    else:
        # Load Dataset from local CSV
        data = pd.read_csv('breast_cancer.csv')
        X = data.drop('target', axis=1).values
        y = data['target'].values  # 0=Malignant, 1=Benign

        # Normalize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Reshape features into "images"
        # 30 features -> 6x5x1, then replicate channels -> 6x5x3
        X_img = np.zeros((X_scaled.shape[0], 6, 5, 3))
        for i in range(3):
            X_img[:,:,:,i] = X_scaled[:, :30].reshape(-1,6,5)

        # Resize to 224x224x3 (MobileNetV2 standard input for better feature extraction)
        X_img_resized = tf.image.resize(X_img, [224,224]).numpy()

        # Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X_img_resized, y, test_size=0.2, random_state=42
        )
        y_train_cat = to_categorical(y_train)
        y_test_cat = to_categorical(y_test)

        # Save preprocessed data to files for future use
        np.save('X_train.npy', X_train)
        np.save('X_test.npy', X_test)
        np.save('y_train_cat.npy', y_train_cat)
        np.save('y_test_cat.npy', y_test_cat)
        print("Preprocessed data saved to local files.")

    return X_train, X_test, y_train_cat, y_test_cat

def build_model():
    # Load MobileNetV2
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dense(64, activation='relu')(x)
    predictions = Dense(2, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=predictions)

    # Freeze base model
    for layer in base_model.layers:
        layer.trainable = False

    # Compile
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def save_model(model, filepath='breast_cancer_model.h5'):
    """
    Save the trained model to HDF5 format.
    """
    model.save(filepath)
    print(f"Model saved to {filepath}")

def load_saved_model(filepath='breast_cancer_model.h5'):
    """
    Load a saved model from HDF5 format.
    """
    model = load_model(filepath)
    print(f"Model loaded from {filepath}")
    return model

def build_tunable_model(hp):
    """
    Build a model with tunable hyperparameters.
    """
    # Load MobileNetV2
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
    x = base_model.output
    x = GlobalAveragePooling2D()(x)

    # Tune the number of units in the first Dense layer
    hp_units1 = hp.Int('units1', min_value=64, max_value=256, step=32)
    x = Dense(units=hp_units1, activation='relu')(x)

    # Tune the number of units in the second Dense layer
    hp_units2 = hp.Int('units2', min_value=32, max_value=128, step=16)
    x = Dense(units=hp_units2, activation='relu')(x)

    predictions = Dense(2, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=predictions)

    # Freeze base model
    for layer in base_model.layers:
        layer.trainable = False

    # Tune the learning rate
    hp_learning_rate = hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])

    # Compile
    model.compile(optimizer=Adam(learning_rate=hp_learning_rate),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def tune_hyperparameters(X_train, y_train_cat, X_test, y_test_cat, max_trials=10, executions_per_trial=1):
    """
    Perform hyperparameter tuning using Keras Tuner.
    """
    tuner = kt.Hyperband(build_tunable_model,
                         objective='val_accuracy',
                         max_epochs=10,
                         factor=3,
                         directory='tuner_dir',
                         project_name='breast_cancer_tuning')

    # Define early stopping
    from tensorflow.keras.callbacks import EarlyStopping
    stop_early = EarlyStopping(monitor='val_loss', patience=5)

    # Search for best hyperparameters
    tuner.search(X_train, y_train_cat,
                 epochs=10,
                 validation_data=(X_test, y_test_cat),
                 callbacks=[stop_early])

    # Get the optimal hyperparameters
    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]

    print(f"""
    The hyperparameter search is complete. The optimal number of units in the first densely-connected
    layer is {best_hps.get('units1')} and the optimal number of units in the second densely-connected
    layer is {best_hps.get('units2')}. The optimal learning rate for the optimizer
    is {best_hps.get('learning_rate')}.
    """)

    # Build the model with the optimal hyperparameters and train it on the data for 10 epochs
    best_model = tuner.hypermodel.build(best_hps)
    history = best_model.fit(X_train, y_train_cat, epochs=10, validation_data=(X_test, y_test_cat))

    return best_model, history

def train_model(model, X_train, y_train_cat):
    # Train Model
    history = model.fit(X_train, y_train_cat, validation_split=0.2, epochs=10, batch_size=16)
    return history

def plot_accuracy_loss(history):
    # Plot Accuracy & Loss
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.subplot(1,2,2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

def plot_sample_predictions(X_test, preds):
    # Sample Predictions
    plt.figure(figsize=(12,6))
    for i in range(min(9, len(X_test))):
        plt.subplot(3,3,i+1)
        plt.imshow(X_test[i])
        label = 'Benign' if np.argmax(preds[i])==1 else 'Malignant'
        plt.title(f"Pred: {label}")
        plt.axis('off')
    plt.tight_layout()
    plt.show()

def evaluate_model(model, X_test, y_test_cat):
    # Evaluate Model
    loss, acc = model.evaluate(X_test, y_test_cat)
    print(f"Test Accuracy: {acc*100:.2f}%")
    return loss, acc

def comprehensive_evaluation(model, X_test, y_test_cat):
    # Get predictions
    y_pred_prob = model.predict(X_test)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = np.argmax(y_test_cat, axis=1)

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:")
    print(cm)

    # Classification Report
    report = classification_report(y_true, y_pred, target_names=['Malignant', 'Benign'])
    print("\nClassification Report:")
    print(report)

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob[:, 1])
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8,6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.show()

    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_pred_prob[:, 1])
    pr_auc = auc(recall, precision)
    plt.figure(figsize=(8,6))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (area = {pr_auc:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.show()

def plot_metrics():
    # Load test data
    _, X_test, _, y_test = load_and_preprocess_data()

    # Load model
    model = load_saved_model('breast_cancer_model.h5')

    # Predict
    y_pred_prob = model.predict(X_test)
    y_pred = np.argmax(y_pred_prob, axis=1)

    # Convert y_test from categorical to class labels
    y_test_labels = np.argmax(y_test, axis=1)

    # Confusion Matrix
    cm = confusion_matrix(y_test_labels, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Benign', 'Malignant'], yticklabels=['Benign', 'Malignant'])
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig('confusion_matrix.png')
    plt.show()

    # Classification Report
    report = classification_report(y_test_labels, y_pred, target_names=['Benign', 'Malignant'], output_dict=True)

    # Bar chart for Precision, Recall, F1
    metrics = ['precision', 'recall', 'f1-score']
    benign = [report['Benign'][m] for m in metrics]
    malignant = [report['Malignant'][m] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width/2, benign, width, label='Benign', color='skyblue')
    ax.bar(x + width/2, malignant, width, label='Malignant', color='salmon')

    ax.set_xlabel('Metrics')
    ax.set_title('Precision, Recall, F1-Score by Class')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    plt.savefig('metrics_bar_chart.png')
    plt.show()

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test_labels, y_pred_prob[:, 1])
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.savefig('roc_curve.png')
    plt.show()

    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test_labels, y_pred_prob[:, 1])

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.savefig('precision_recall_curve.png')
    plt.show()

def compute_metrics():
    # Load test data
    _, X_test, _, y_test_cat = load_and_preprocess_data()

    # Load the saved model
    model = load_saved_model()

    # Get predictions
    y_pred_prob = model.predict(X_test)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = np.argmax(y_test_cat, axis=1)

    # Accuracy
    loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"Test Accuracy: {acc*100:.2f}%")

    # Comprehensive evaluation (includes precision, recall, F1)
    comprehensive_evaluation(model, X_test, y_test_cat)

    # MSE (Mean Squared Error) on probabilities
    mse = mean_squared_error(y_true, y_pred_prob[:, 1])  # Using probability for positive class
    print(f"Mean Squared Error (MSE): {mse:.4f}")

def show_accuracy():
    # Load test data
    _, X_test, _, y_test_cat = load_and_preprocess_data()

    # Load the saved model
    model = load_saved_model()

    # Evaluate and print accuracy
    loss, acc = evaluate_model(model, X_test, y_test_cat)
    print(f"Model Test Accuracy: {acc*100:.2f}%")

def display_sample_images(num_samples=9):
    """
    Display sample preprocessed images from the training set.
    """
    X_train, _, _, _ = load_and_preprocess_data()

    plt.figure(figsize=(12, 6))
    for i in range(min(num_samples, len(X_train))):
        plt.subplot(3, 3, i + 1)
        plt.imshow(X_train[i])
        plt.title(f"Sample Image {i+1}")
        plt.axis('off')
    plt.tight_layout()
    plt.show()
