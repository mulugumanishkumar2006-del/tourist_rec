import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer

# Load places data
df = pd.read_csv("data/processed/places.csv")

# TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    stop_words='english'
)

# Create TF-IDF matrix
tfidf_matrix = vectorizer.fit_transform(
    df['description_clean']
)

# Save model
joblib.dump(
    (vectorizer, tfidf_matrix, df),
    "models/cb_tfidf.joblib"
)

print("Content-based model trained successfully.")