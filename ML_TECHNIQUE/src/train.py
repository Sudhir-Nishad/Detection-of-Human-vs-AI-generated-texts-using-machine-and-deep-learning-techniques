def train_model(model, X_train, y_train):
    print("Training model...")
    model.fit(X_train, y_train)
    print("Training complete.")
    return model
