from src.data_loader import load_all_data
from src.preprocess import preprocess_data
from src.model import build_model
from src.train import train_model
from sklearn.metrics import classification_report, accuracy_score
import gc

# Step 1: Load the dataset
df = load_all_data("data")

# Step 2: Preprocess the data
X_train, X_test, y_train, y_test = preprocess_data(df)

# Step 3: Build the model
model = build_model()

# ✅ Step 4: Train the model
model = train_model(model, X_train, y_train)

# ✅ Step 5: Make predictions (after training)
y_pred = model.predict(X_test)

# Step 6: Evaluate
print("\n📊 Accuracy Score:", accuracy_score(y_test, y_pred))
print("\n📈 Classification Report:\n", classification_report(y_test, y_pred))

# Optional: Free memory
# del model
# gc.collect()
