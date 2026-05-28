import pandas as pd
import pickle

# Load data
df = pd.read_csv("data/processed/cleaned_data.csv")

# Average ratings
recommendations = (
    df.groupby("place_name")["rating"]
    .mean()
    .sort_values(ascending=False)
)

# Save model
with open("models/cf_svd.pkl", "wb") as f:
    pickle.dump(recommendations, f)

print("Simple recommendation model created.")