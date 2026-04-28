import time
import logging
import numpy as np
from typing import List
from sentence_transformers import SentenceTransformer
from config.settings import settings

logger = logging.getLogger(__name__)

class Embedder:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(Embedder, cls).__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self):
        logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
        self.model = SentenceTransformer(settings.EMBEDDING_MODEL)
        
    def embed_chunks(self, chunks: List[str], batch_size: int = 64) -> np.ndarray:
        """
        Generates embeddings for a list of text chunks.
        Handles batching internally for large documents.
        """
        if not chunks:
            return np.array([])

        start_time = time.time()
        
        # model.encode handles batching internally if batch_size is provided
        embeddings = self.model.encode(
            chunks, 
            batch_size=batch_size, 
            show_progress_bar=False,
            convert_to_numpy=True
        )
        
        end_time = time.time()
        elapsed_ms = (end_time - start_time) * 1000
        logger.info(f"Generated embeddings for {len(chunks)} chunks in {elapsed_ms:.2f} ms")
        
        return embeddings

# Global instance
_embedder = None

def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder

def embed_chunks(chunks: List[str], batch_size: int = 64) -> np.ndarray:
    return get_embedder().embed_chunks(chunks, batch_size=batch_size)
