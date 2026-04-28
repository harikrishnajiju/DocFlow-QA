import time
import logging
from typing import List, Dict, Any

from ingestion.embedder import get_embedder
from retrieval.vector_store import get_vector_store

logger = logging.getLogger(__name__)

def retrieve(question: str, top_k: int = 5, document_id: str = None) -> List[Dict[str, Any]]:
    """
    Retrieve top_k chunks for a given question.
    Optionally filter by document_id.
    """
    start_time = time.time()
    
    embedder = get_embedder()
    vector_store = get_vector_store()
    
    # 1. Embed the question
    query_embedding = embedder.embed_chunks([question])[0]
    
    # 2. Search FAISS index
    # We might need to fetch more chunks if we need to filter by document_id
    fetch_k = top_k * 5 if document_id else top_k
    results = vector_store.search(query_embedding, top_k=fetch_k)
    
    # 3. Filter by document_id if provided
    if document_id:
        filtered_results = [r for r in results if r["metadata"].get("document_id") == document_id]
        results = filtered_results[:top_k]
    
    end_time = time.time()
    latency_ms = (end_time - start_time) * 1000
    
    logger.info(f"Retrieved {len(results)} chunks for question '{question[:30]}...' in {latency_ms:.2f} ms")
    
    return results
