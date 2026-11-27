import json
import numpy as np
from sentence_transformers import SentenceTransformer

def main():
    with open("papers.json", "r", encoding="utf-8") as f:
        papers = json.load(f)

    corpus = [f"{p['title']}. {p['abstract']}" for p in papers]

    print("Loading lightweight embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = model.encode(corpus, normalize_embeddings=True, show_progress_bar=True)

    np.save("embeddings.npy", embeddings.astype(np.float32))
    print(f"Saved {embeddings.shape[0]} vectors of dimension {embeddings.shape[1]} to embeddings.npy")

if __name__ == "__main__":
    main()