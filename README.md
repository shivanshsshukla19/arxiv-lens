# ArXivLens — Dense Vector Semantic Search Engine

A lightweight, self-contained semantic retrieval engine indexing 500 recent arXiv Computer Science & AI papers (`cs.AI`, `cs.LG`, `cs.CL`, `cs.CV`) without external LLM APIs.

## Architecture
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense embeddings)
- **Vector Retrieval:** Pre-normalized $L_2$ unit vectors (`embeddings.npy`) enabling exact cosine similarity via a single NumPy matrix-vector dot product ($\cos \theta = D \cdot q$) in ~22 ms
- **Backend & UI:** FastAPI, Pydantic, and Tailwind CSS