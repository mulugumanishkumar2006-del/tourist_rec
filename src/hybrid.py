import pandas as pd
import pickle
import joblib
from sklearn.metrics.pairwise import cosine_similarity

# Load processed data
PLACES = pd.read_csv("data/processed/places.csv")

# Load recommendation model
with open("models/cf_svd.pkl", "rb") as f:
    POPULAR = pickle.load(f)

# Load TF-IDF model
VECTORIZER, MAT, DF = joblib.load("models/cb_tfidf.joblib")


def recommend_user(k=5):

    top_places = POPULAR.head(k)

    return top_places


def similar_place(place_name, k=5):

    idx = DF[DF['place_name'] == place_name].index

    if len(idx) == 0:
        return []

    idx = idx[0]

    sims = cosine_similarity(
        MAT[idx],
        MAT
    ).ravel()

    similar_idx = sims.argsort()[::-1][1:k+1]

    return DF.iloc[similar_idx][
        ['place_name', 'description_clean']
    ]


if __name__ == "__main__":

    print("\nTop Recommendations:\n")

    print(recommend_user())

    print("\nSimilar Places:\n")

    print(similar_place("Taj Mahal"))