# ------------------------------------
# Personalized Ad Recommendation API
# ------------------------------------
import pymongo
import pandas as pd
from cryptography.fernet import Fernet
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import nest_asyncio
import uvicorn

# ---------------- Step 1: Setup MongoDB ----------------
client = pymongo.MongoClient("mongodb://localhost:27017/")
db = client["user_data"]
collection = db["chat_logs"]

# ---------------- Step 2: Encryption/Decryption ----------------
key = Fernet.generate_key()
cipher = Fernet(key)

# Sample ads dataset
ads = [
    "Buy the latest running shoes at discount",
    "Trendy jackets and sneakers collection",
    "Professional football and training gear",
    "Smart watches for fitness tracking",
    "Casual wear for everyday comfort"
]

# ---------------- Step 3: FastAPI App ----------------
app = FastAPI(title="Ad Recommendation API")

class UserRequest(BaseModel):
    user_id: int

def get_recommendations(user_id: int, top_n: int = 3):
    # Fetch chat for given user
    user_chat_record = collection.find_one({"user_id": user_id}, {"_id": 0, "chat": 1})

    if not user_chat_record:
        return None
    
    # Decrypt chat
    decrypted_chat = cipher.decrypt(user_chat_record["chat"]).decode("utf-8")

    # Build corpus (user chat + ads)
    corpus = [decrypted_chat] + ads

    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus)

    # Compare user chat with ads
    user_vec = tfidf_matrix[0]
    ad_vecs = tfidf_matrix[1:]

    similarity = cosine_similarity(user_vec, ad_vecs)
    top_ad_idx = similarity.argsort()[0][-top_n:][::-1]

    recommendations = [ads[idx] for idx in top_ad_idx]
    return {
        "user_id": user_id,
        "chat": decrypted_chat,
        "recommended_ads": recommendations
    }

@app.post("/recommend")
def recommend_ads(request: UserRequest):
    result = get_recommendations(request.user_id)
    if not result:
        raise HTTPException(status_code=404, detail="User not found in database")
    return result

# ---------------- Run the API ----------------
if __name__ == "__main__":
    # Run API with: python this_file.py
    nest_asyncio.apply()  # Allow nested event loops
uvicorn.run(app, host="127.0.0.1", port=8000)
