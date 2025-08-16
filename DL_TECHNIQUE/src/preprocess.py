from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def preprocess_data_deep(df, max_words=10000, max_len=200):
    df = df[["text", "source"]].dropna()
    
    # Encode labels: human/ai -> 0/1
    ohe = OneHotEncoder(sparse=False, handle_unknown='ignore')
    labels = ohe.fit_transform(df[["source"]])
    df["label_encoded"] = labels.argmax(axis=1)
    
    # Tokenize text
    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(df["text"])
    sequences = tokenizer.texts_to_sequences(df["text"])
    padded = pad_sequences(sequences, maxlen=max_len, padding='post', truncating='post')

    X = padded
    y = df["label_encoded"].values

    return train_test_split(X, y, test_size=0.2, random_state=42), tokenizer
