import os
import joblib
from tensorflow.keras.callbacks import ModelCheckpoint

def train_deep_model(model, X_train, y_train, X_val, y_val, save_path="models/deep_model.h5"):
    os.makedirs("models", exist_ok=True)
    
    # Save best model checkpoint
    checkpoint = ModelCheckpoint(save_path, monitor='val_accuracy', save_best_only=True, verbose=1)
    
    print("Training deep learning model...")
    model.fit(X_train, y_train, validation_data=(X_val, y_val),
              epochs=5, batch_size=128, callbacks=[checkpoint])
    
    print("✅ Model training complete. Best model saved.")
    return model
