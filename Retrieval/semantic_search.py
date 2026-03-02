import pandas as pd
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import os
import re

# -----------------------------
# CONFIGURATION
# -----------------------------
DATA_PATH = "data/processed/shl_with_text.csv"
EMBEDDINGS_PATH = "embeddings/shl_embeddings.pkl"
MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_TOP_K = 5
SIMILARITY_THRESHOLD = 0.40

# -----------------------------
# LOAD DATA & MODEL
# -----------------------------
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"{DATA_PATH} not found")

if not os.path.exists(EMBEDDINGS_PATH):
    raise FileNotFoundError(f"{EMBEDDINGS_PATH} not found")

print("Loading data...")
df = pd.read_csv(DATA_PATH)

print("Loading embeddings...")
with open(EMBEDDINGS_PATH, "rb") as f:
    embeddings = pickle.load(f)

print("Loading model...")
model = SentenceTransformer(MODEL_NAME)

print("Semantic search system ready.\n")


# -----------------------------
# SEARCH FUNCTION
# -----------------------------
def search(query: str, top_k: int = DEFAULT_TOP_K):

    if not query or len(query.strip()) == 0:
        return pd.DataFrame(columns=["name", "url", "score_percent", "explanation"])

    # Encode query
    query_embedding = model.encode([query])

    # Cosine similarity
    similarities = cosine_similarity(query_embedding, embeddings)[0]

    # -----------------------------
    # Keyword Boosting
    # -----------------------------
    query_words = query.lower().split()

    for idx in range(len(df)):
        title = df.iloc[idx]["name"].lower()
        if any(word in title for word in query_words):
            similarities[idx] += 0.05

    # -----------------------------
    # Duration Boosting
    # -----------------------------
    duration_match = re.search(r'(\d+)\s*minutes?', query.lower())

    if duration_match:
        for idx in range(len(df)):
            desc = df.iloc[idx]["description"].lower()
            if "short" in desc or "job focused" in desc:
                similarities[idx] += 0.03

    # Sort
    sorted_indices = np.argsort(similarities)[::-1]

    # Threshold filter
    filtered_indices = [
        idx for idx in sorted_indices
        if similarities[idx] >= SIMILARITY_THRESHOLD
    ]

    top_indices = filtered_indices[:top_k]

    if len(top_indices) == 0:
        return pd.DataFrame(columns=["name", "url", "score_percent", "explanation"])

    # Build results
    results = df.iloc[top_indices][["name", "url", "description"]].copy()
    results["score"] = similarities[top_indices]
    results["score_percent"] = (results["score"] * 100).round(2)
    results["explanation"] = results["description"].fillna("").str[:200] + "..."

    results = results[["name", "url", "score_percent", "explanation"]]
    results = results.reset_index(drop=True)

    return results


# -----------------------------
# CLI TEST MODE
# -----------------------------
if __name__ == "__main__":
    print("SHL Assessment Semantic Search")
    print("--------------------------------")

    while True:
        user_query = input("\nEnter hiring requirement (or type 'exit'): ")

        if user_query.lower() == "exit":
            break

        results = search(user_query)

        if results.empty:
            print("\nNo strong matches found. Try a more specific query.")
        else:
            print("\nTop Recommendations:\n")
            for i, row in results.iterrows():
                print(f"{i+1}. {row['name']}")
                print(f"   Match Score: {row['score_percent']:.2f}%")
                print(f"   URL: {row['url']}")
                print(f"   Why recommended: {row['explanation']}")
                print("-" * 80)