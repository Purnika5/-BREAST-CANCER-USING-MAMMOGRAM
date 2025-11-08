~import keras_tuner as kt
from utils import build_tunable_model, load_and_preprocess_data, save_model

# Load data
X_train, X_test, y_train_cat, y_test_cat = load_and_preprocess_data()

# Load tuner
tuner = kt.Hyperband(build_tunable_model,
                     objective='val_accuracy',
                     max_epochs=10,
                     factor=3,
                     directory='tuner_dir',
                     project_name='breast_cancer_tuning')

# Get best hyperparameters
best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]

print(f'Best units1: {best_hps.get("units1")}, units2: {best_hps.get("units2")}, lr: {best_hps.get("learning_rate")}')

# Build and train the best model
best_model = tuner.hypermodel.build(best_hps)
history = best_model.fit(X_train, y_train_cat, epochs=10, validation_data=(X_test, y_test_cat))

# Save the model
save_model(best_model, 'breast_cancer_model.h5')
