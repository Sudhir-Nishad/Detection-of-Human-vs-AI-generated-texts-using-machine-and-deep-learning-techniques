from sklearn.metrics import classification_report, accuracy_score

def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    print("Evaluation Results:")
    print(classification_report(y_test, preds))
    print("Accuracy:", accuracy_score(y_test, preds))
