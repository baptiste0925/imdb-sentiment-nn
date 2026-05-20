import os
import json
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)


CONFIG = {
    "dataset": "data/imdb_balanced_10k.csv",
    "test_size": 0.2,
    "random_state": 42,
    "max_features": 10000,
    "hidden_dim": 256,
    "dropout": 0.3,
    "epochs": 20,
    "batch_size": 64,
    "learning_rate": 0.0005,
    "hf_username": "baptistezhang",
    "hf_repo_name": "imdb-sentiment-nn"
}

def preprocess_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return ' '.join(tokens)

class SentimentNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

def main():
    print("=== Starting Training ===")

    df = pd.read_csv(CONFIG["dataset"])
    df['cleaned_review'] = df['text'].apply(preprocess_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_review'], df['label'],
        test_size=CONFIG['test_size'],
        random_state=CONFIG['random_state'],
        stratify=df['label']
    )

    vectorizer = TfidfVectorizer(
        max_features=CONFIG['max_features'],
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    X_train_tfidf = vectorizer.fit_transform(X_train).toarray()
    X_test_tfidf = vectorizer.transform(X_test).toarray()

    X_train_tensor = torch.tensor(X_train_tfidf, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)
    X_test_tensor = torch.tensor(X_test_tfidf, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1)

    model = SentimentNN(X_train_tfidf.shape[1], CONFIG['hidden_dim'], CONFIG['dropout'])
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])

    model.train()
    for epoch in range(CONFIG['epochs']):
        total_loss = 0
        for i in range(0, len(X_train_tensor), CONFIG['batch_size']):
            bx = X_train_tensor[i:i+CONFIG['batch_size']]
            by = y_train_tensor[i:i+CONFIG['batch_size']]
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        with torch.no_grad():
            yp = (model(X_test_tensor) > 0.5).float()
        acc = accuracy_score(y_test_tensor, yp)
        print(f"Epoch {epoch+1:2d} | Loss: {total_loss:.4f} | Acc: {acc:.4f}")
        model.train()

    model.eval()
    with torch.no_grad():
        y_pred_class = (model(X_test_tensor) > 0.5).float()
    acc = accuracy_score(y_test_tensor, y_pred_class)
    f1 = f1_score(y_test_tensor, y_pred_class)

    print("\n=== Final Results ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Score: {f1:.4f}")

    torch.save(model.state_dict(), "model.pt")
    joblib.dump(vectorizer, "vectorizer.pkl")

    with open("config.json", "w") as f:
        json.dump(CONFIG, f, indent=2)
    with open("metrics.json", "w") as f:
        json.dump({"accuracy": float(acc), "f1": float(f1)}, f, indent=2)

if __name__ == "__main__":
    main()