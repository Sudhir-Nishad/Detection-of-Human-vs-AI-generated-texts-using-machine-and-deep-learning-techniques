import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

def preprocess_data(df):
    # Use correct columns: 'text' and 'source'
    df = df[["text", "source"]].dropna()

    # Show unique source labels to verify
    print("Unique source labels:", df["source"].unique())

    # One-hot encode the 'source' column (e.g., human / ai)
    ohe = OneHotEncoder(sparse=False, handle_unknown='ignore')
    labels = ohe.fit_transform(df[["source"]])  # shape: (N, 2)

    # Convert one-hot labels to class index (0 or 1)
    df["label_encoded"] = labels.argmax(axis=1)

    X = df["text"]
    y = df["label_encoded"]

    return train_test_split(X, y, test_size=0.2, random_state=42)
