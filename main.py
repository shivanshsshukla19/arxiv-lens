import json
import time
from pathlib import Path
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
import onnxruntime as ort

app = FastAPI(title="ArXivLens")

REPO_ID = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer_path = hf_hub_download(repo_id=REPO_ID, filename="tokenizer.json")
model_path = hf_hub_download(repo_id=REPO_ID, filename="onnx/model.onnx")

tokenizer = Tokenizer.from_file(tokenizer_path)
tokenizer.enable_truncation(max_length=256)
tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

with open("papers.json", "r", encoding="utf-8") as f:
    PAPERS = json.load(f)

DOC_EMBEDDINGS = np.load("embeddings.npy").astype(np.float32)


def encode_query(text: str) -> np.ndarray:
    encoded = tokenizer.encode(text)
    input_ids = np.array([encoded.ids], dtype=np.int64)
    attention_mask = np.array([encoded.attention_mask], dtype=np.int64)
    token_type_ids = np.zeros_like(input_ids, dtype=np.int64)

    outputs = session.run(
        None,
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        },
    )
    token_embeddings = outputs[0]
    mask_expanded = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
    sum_embeddings = np.sum(token_embeddings * mask_expanded, axis=1)
    sum_mask = np.clip(mask_expanded.sum(axis=1), a_min=1e-9, a_max=None)
    pooled = (sum_embeddings / sum_mask)[0]
    norm = np.linalg.norm(pooled)
    return pooled / max(norm, 1e-9)


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


@app.get("/", response_class=HTMLResponse)
def serve_home():
    return Path("index.html").read_text(encoding="utf-8")


@app.post("/search")
def search_papers(req: SearchRequest):
    t0 = time.perf_counter()
    q_vec = encode_query(req.query)
    scores = DOC_EMBEDDINGS @ q_vec
    top_indices = np.argsort(scores)[::-1][: req.top_k]
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    results = []
    for idx in top_indices:
        paper = PAPERS[int(idx)].copy()
        paper["similarity"] = round(float(scores[idx]), 4)
        results.append(paper)

    return {
        "results": results,
        "latency_ms": latency_ms,
        "total_indexed": len(PAPERS),
    }