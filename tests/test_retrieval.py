import pytest
import numpy as np
from retrieval.vector_store import FAISSStore

def test_faiss_store():
    dim = 384
    store = FAISSStore(embedding_dim=dim)
    
    embeddings = np.random.random((5, dim)).astype("float32")
    chunks = [f"chunk {i}" for i in range(5)]
    metadata = [{"id": i} for i in range(5)]
    
    store.build_index(embeddings, chunks, metadata)
    assert store.index.ntotal == 5
    
    query_emb = np.random.random((1, dim)).astype("float32")
    results = store.search(query_emb, top_k=2)
    
    assert len(results) == 2
    assert "text" in results[0]
    assert "score" in results[0]
    assert "metadata" in results[0]
