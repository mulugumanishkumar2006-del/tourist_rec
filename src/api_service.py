from fastapi import FastAPI, HTTPException
from hybrid import recommend_user, similar_place
app = FastAPI(title="Tourist Recommender API")

@app.get("/recommend/user/{uid}")
def rec_user(uid:int, k:int=5):
    try:
        df = recommend_user(uid, k=int(k))
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))
    return df.to_dict(orient="records")

@app.get("/similar/place/{place_id}")
def rec_item(place_id:int, k:int=5):
    try:
        df = similar_place(place_id, k=int(k))
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))
    return df.to_dict(orient="records")