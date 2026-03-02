import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np
import pickle

# Load cleaned data
df = pd.read_csv("Data/processed/shl_clean.csv")

# Combine text
df["combined_text"] = df["name"] + ". " + df["description"]

print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Generating embeddings...")
embeddings = model.encode(df["combined_text"].tolist(), show_progress_bar=True)

# Save embeddings
with open("embeddings/shl_embeddings.pkl", "wb") as f:
    pickle.dump(embeddings, f)

# Save updated dataframe
df.to_csv("Data/processed/shl_with_text.csv", index=False)

print("Embeddings saved successfully.")
print("Total embeddings:", len(embeddings))