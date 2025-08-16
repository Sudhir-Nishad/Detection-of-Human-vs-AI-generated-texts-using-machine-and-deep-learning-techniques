from src.data_loader import load_all_data
from src.preprocess import preprocess_data_deep
from src.model import build_deep_model
from src.train import train_deep_model
from tensorflow.keras.models import load_model
import os

# Constants
MAX_WORDS = 10000
MAX_LEN = 200
MODEL_PATH = "models/deep_model.h5"

# Load and preprocess data
df = load_all_data("data")
(X_train, X_test, y_train, y_test), tokenizer = preprocess_data_deep(df, MAX_WORDS, MAX_LEN)

# Train or load model
if os.path.exists(MODEL_PATH):
    print(f"📦 Loading saved deep model from {MODEL_PATH}")
    model = load_model(MODEL_PATH)
else:
    model = build_deep_model(MAX_WORDS, MAX_LEN)
    model = train_deep_model(model, X_train, y_train, X_test, y_test, save_path=MODEL_PATH)

# Evaluate
loss, acc = model.evaluate(X_test, y_test)
print(f"\n📊 Accuracy: {acc:.4f}")
