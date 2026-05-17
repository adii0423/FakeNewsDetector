import numpy as np
import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import re
import string

MODEL_PATH = 'model.pkl'
VECTORIZER_PATH = 'vectorizer.pkl'

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text

def train_model():
    print("Loading datasets...")
    print("=" * 50)
    all_dfs = []

    # Load ISOT Fake dataset
    if os.path.exists('Fake.csv'):
        fake_df = pd.read_csv('Fake.csv')
        fake_df['content'] = fake_df['title'].fillna('') + ' ' + fake_df['text'].fillna('')
        fake_df['label'] = 0
        all_dfs.append(fake_df[['content', 'label']])
        print(f"✅ ISOT Fake news loaded: {len(fake_df)} articles")
    else:
        print("❌ Fake.csv not found!")

    # Load ISOT True dataset
    if os.path.exists('True.csv'):
        true_df = pd.read_csv('True.csv')
        true_df['content'] = true_df['title'].fillna('') + ' ' + true_df['text'].fillna('')
        true_df['label'] = 1
        all_dfs.append(true_df[['content', 'label']])
        print(f"✅ ISOT Real news loaded: {len(true_df)} articles")
    else:
        print("❌ True.csv not found!")

    # Load Scraped Google News as Real news
    if os.path.exists('ScrapedNews.csv'):
        scraped_df = pd.read_csv('ScrapedNews.csv')
        scraped_df['content'] = scraped_df['text'].fillna('')
        scraped_df['label'] = 1
        all_dfs.append(scraped_df[['content', 'label']])
        print(f"✅ Scraped Real news loaded: {len(scraped_df)} articles")
    else:
        print("⚠️ ScrapedNews.csv not found — run scrape_news.py first!")

    if not all_dfs:
        print("❌ No datasets found!")
        return None, None

    # Combine all datasets
    df = pd.concat(all_dfs, ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df['content'] = df['content'].apply(clean_text)
    df = df[df['content'].str.len() > 20]

    print("=" * 50)
    print(f"Total articles: {len(df)}")
    print(f"Fake: {len(df[df['label']==0])} | Real: {len(df[df['label']==1])}")

    X = df['content']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("\nVectorizing text...")
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("Training model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    acc = accuracy_score(y_test, model.predict(X_test_vec))
    print(f"\n✅ Model trained! Accuracy: {acc*100:.2f}%")

    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    with open(VECTORIZER_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)

    print("✅ Model saved successfully!")
    return model, vectorizer

def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        return train_model()
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

def predict_news(text):
    model, vectorizer = load_model()
    cleaned = clean_text(text)
    X = vectorizer.transform([cleaned])
    prediction = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    label = "REAL" if prediction == 1 else "FAKE"
    confidence = proba[prediction]
    return label, confidence

if __name__ == '__main__':
    train_model()