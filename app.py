import streamlit as st
import pandas as pd
import pickle
import joblib
from sklearn.metrics.pairwise import cosine_similarity

# Page title
st.title("Tourist Recommendation System")

# Load models
with open("models/cf_svd.pkl", "rb") as f:
    popular = pickle.load(f)

vectorizer, matrix, df = joblib.load(
    "models/cb_tfidf.joblib"
)

# Show top recommendations
st.header("Top Tourist Places")

top_places = popular.head(5)

for place, rating in top_places.items():
    st.write(f"⭐ {place} — Rating: {rating:.1f}")

# Similar place recommender
st.header("Find Similar Places")

place_name = st.text_input(
    "Enter tourist place name",
    "Taj Mahal"
)

if st.button("Recommend"):

    idx = df[df['place_name'] == place_name].index

    if len(idx) == 0:
        st.error("Place not found")

    else:
        idx = idx[0]

        sims = cosine_similarity(
            matrix[idx],
            matrix
        ).ravel()

        similar_idx = sims.argsort()[::-1][1:6]

        st.subheader("Recommended Places")

        for i in similar_idx:
            st.write(df.iloc[i]['place_name'])