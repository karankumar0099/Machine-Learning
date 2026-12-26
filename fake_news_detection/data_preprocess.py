import re
import string
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download("stopwords", quiet=True)
STOP = set(stopwords.words("english"))
STEMMER = PorterStemmer()


def clean_text(text):
    text = text.lower()
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>+", "", text)
    text = re.sub(r"[{}]".format(re.escape(string.punctuation)), "", text)
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"\w*\d\w*", "", text)
    tokens = [STEMMER.stem(w) for w in text.split() if w not in STOP]
    return " ".join(tokens)


def prepare_data(csv_path, test_size=0.2, random_state=42):
    import pandas as pd

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["text", "label"])
    df["clean"] = df["text"].astype(str).apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=test_size, random_state=random_state, stratify=df["label"]
    )

    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    return X_train_vec, X_test_vec, y_train, y_test, vectorizer


def save_vectorizer(vectorizer, path="models/vectorizer.joblib"):
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(vectorizer, path)


def load_vectorizer(path="models/vectorizer.joblib"):
    return joblib.load(path)
