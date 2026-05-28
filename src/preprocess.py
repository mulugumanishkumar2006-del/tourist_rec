import pandas as pd
import re
from pathlib import Path
from nltk.corpus import stopwords
from nltk import download

# Download stopwords
download('stopwords', quiet=True)

STOPWORDS = set(stopwords.words('english'))

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")

PROC_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(txt: str) -> str:
    txt = re.sub(r"<.+?>", " ", str(txt))
    txt = re.sub(r"[^A-Za-z ]+", " ", txt.lower())

    return " ".join(
        [w for w in txt.split() if w not in STOPWORDS]
    )


def run():

    # Load dataset
    df = pd.read_csv(RAW_DIR / "attractions.csv")

    # Clean descriptions
    df['description_clean'] = df['description'].apply(clean_text)

    # Create numeric user IDs
    user2id = {
        u: i for i, u in enumerate(df.user_id.unique())
    }

    # Create numeric place IDs using place_name
    place2id = {
        p: i for i, p in enumerate(df.place_name.unique())
    }

    df['uid'] = df.user_id.map(user2id)

    df['pid'] = df.place_name.map(place2id)

    # Create places dataframe
    places = (
        df[['pid', 'place_name', 'category', 'description_clean']]
        .drop_duplicates('pid')
        .reset_index(drop=True)
    )

    # Save places
    places.to_csv(
        PROC_DIR / "places.csv",
        index=False
    )

    # Create interactions dataframe
    inter = df[['uid', 'pid', 'rating']]

    # Save interactions
    inter.to_csv(
        PROC_DIR / "interactions.csv",
        index=False
    )

    print(
        "Saved",
        len(places),
        "places and",
        len(inter),
        "interactions"
    )


if __name__ == "__main__":
    run()