import json
import time
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

app = FastAPI(title="ArXivLens Semantic Search")

with open("papers.json", "r", encoding="utf-8") as f:
    PAPERS = json.load(f)

DOC_EMBEDDINGS = np.load("embeddings.npy")
MODEL = SentenceTransformer("all-MiniLM-L6-v2")

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=300)
    top_k: int = Field(default=5, ge=1, le=20)

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/search")
def search_papers(req: SearchRequest):
    start = time.perf_counter()

    query_vec = MODEL.encode([req.query], normalize_embeddings=True)[0]
    scores = np.dot(DOC_EMBEDDINGS, query_vec)
    top_indices = np.argsort(scores)[::-1][:req.top_k]

    results = []
    for idx in top_indices:
        paper = PAPERS[int(idx)]
        results.append({
            "id": paper["id"],
            "title": paper["title"],
            "category": paper["category"],
            "abstract": paper["abstract"],
            "similarity": round(float(scores[idx]), 4)
        })

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return {
        "query": req.query,
        "latency_ms": latency_ms,
        "total_indexed": len(PAPERS),
        "results": results
    }