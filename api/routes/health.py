from fastapi import APIRouter
from config.settings import settings
from retrieval.vector_store import get_vector_store

router = APIRouter()

@router.get("/")
def health_check():
    """
    Health check endpoint.
    Checks if FAISS index is loaded and reports basic system information.
    """
    vector_store = get_vector_store()
    
    # Check if index exists and has items
    index_loaded = vector_store.index is not None and vector_store.index.ntotal > 0
    
    return {
        "status": "ok",
        "version": "1.0.0",
        "embedding_model": settings.EMBEDDING_MODEL,
        "llm_primary": "gpt-4o",
        "llm_fallback": settings.OLLAMA_MODEL,
        "index_loaded": index_loaded,
        "index_size": vector_store.index.ntotal if vector_store.index else 0
    }
