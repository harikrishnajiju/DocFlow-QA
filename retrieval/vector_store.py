import os
import json
import faiss
import numpy as np
import logging
from typing import List, Dict, Any
from config.settings import settings

logger = logging.getLogger(__name__)

class FAISSStore:
    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        self.index = faiss.IndexFlatL2(embedding_dim)
        self.chunks: List[str] = []
        self.metadata: List[Dict[str, Any]] = []

    def build_index(self, embeddings: np.ndarray, chunks: List[str], metadata: List[Dict[str, Any]]) -> None:
        """
        Build a new FAISS index from scratch, replacing any existing index.
        """
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.chunks = []
        self.metadata = []
        self.add_to_index(embeddings, chunks, metadata)

    def add_to_index(self, embeddings: np.ndarray, chunks: List[str], metadata: List[Dict[str, Any]]) -> None:
        """
        Add new embeddings to the existing FAISS index.
        """
        if len(embeddings) != len(chunks) or len(embeddings) != len(metadata):
            raise ValueError("Embeddings, chunks, and metadata must have the same length.")
        
        if len(embeddings) == 0:
            return

        # FAISS expects float32
        embeddings = np.array(embeddings).astype("float32")
        self.index.add(embeddings)
        self.chunks.extend(chunks)
        self.metadata.extend(metadata)
        logger.info(f"Added {len(embeddings)} items to FAISS index. Total index size: {self.index.ntotal}")

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search the FAISS index for the closest chunks.
        """
        if self.index.ntotal == 0:
            return []

        # query_embedding shape should be (1, embedding_dim)
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)
            
        query_embedding = query_embedding.astype("float32")
        
        # Determine actual top_k (cannot exceed ntotal)
        k = min(top_k, self.index.ntotal)
        if k == 0:
            return []

        distances, indices = self.index.search(query_embedding, k)
        
        results = []
        for i in range(k):
            idx = int(indices[0][i])
            if idx != -1 and idx < len(self.chunks):
                results.append({
                    "text": self.chunks[idx],
                    "score": float(distances[0][i]),
                    "metadata": self.metadata[idx]
                })
        
        return results

    def save_index(self, directory_path: str) -> None:
        """
        Save the FAISS index and the associated chunks/metadata to disk.
        """
        os.makedirs(directory_path, exist_ok=True)
        
        index_file = os.path.join(directory_path, "index.faiss")
        faiss.write_index(self.index, index_file)
        
        data_file = os.path.join(directory_path, "store_data.json")
        with open(data_file, "w", encoding="utf-8") as f:
            json.dump({
                "chunks": self.chunks,
                "metadata": self.metadata,
                "embedding_dim": self.embedding_dim
            }, f, ensure_ascii=False, indent=2)
            
        logger.info(f"Saved FAISS index with {self.index.ntotal} items to {directory_path}")

    def load_index(self, directory_path: str) -> None:
        """
        Load the FAISS index and the associated chunks/metadata from disk.
        """
        index_file = os.path.join(directory_path, "index.faiss")
        data_file = os.path.join(directory_path, "store_data.json")
        
        if not os.path.exists(index_file) or not os.path.exists(data_file):
            logger.info(f"No existing FAISS index found at {directory_path}. Starting fresh.")
            return
            
        self.index = faiss.read_index(index_file)
        
        with open(data_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.chunks = data.get("chunks", [])
            self.metadata = data.get("metadata", [])
            self.embedding_dim = data.get("embedding_dim", self.embedding_dim)
            
        logger.info(f"Loaded FAISS index with {self.index.ntotal} items from {directory_path}")

# Global instance
_vector_store = None

def get_vector_store() -> FAISSStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = FAISSStore()
    return _vector_store
