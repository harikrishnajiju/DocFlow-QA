import os
import time
import logging
from typing import List
from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, BackgroundTasks, status
from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import settings
from storage.database import get_db, AsyncSessionLocal
from storage.repository import save_document, update_document_status, get_document, get_all_documents, delete_document
from ingestion.pdf_loader import extract_text_from_pdf
from ingestion.chunker import chunk_recursive
from ingestion.embedder import get_embedder
from retrieval.vector_store import get_vector_store

logger = logging.getLogger(__name__)

router = APIRouter()

async def process_document(document_id: str, file_path: str, filename: str):
    """
    Background task to process the uploaded PDF.
    """
    start_time = time.time()
    
    # We need a new session for the background task
    async with AsyncSessionLocal() as db:
        try:
            # 1. Extract text
            logger.info(f"Extracting text from {filename}...")
            text = extract_text_from_pdf(file_path)
            
            # 2. Chunk text
            logger.info(f"Chunking text for {filename}...")
            chunks = chunk_recursive(text, settings.CHUNK_SIZE_B, settings.CHUNK_OVERLAP)
            num_chunks = len(chunks)
            
            # 3. Embed chunks
            logger.info(f"Embedding {num_chunks} chunks for {filename}...")
            embedder = get_embedder()
            embeddings = embedder.embed_chunks(chunks)
            
            # 4. Add to FAISS index
            logger.info(f"Adding chunks to FAISS index...")
            metadata = [
                {
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_index": i,
                    "chunk_size": settings.CHUNK_SIZE_B
                }
                for i in range(num_chunks)
            ]
            vector_store = get_vector_store()
            vector_store.add_to_index(embeddings, chunks, metadata)
            
            # Save index to disk
            vector_store.save_index(settings.FAISS_INDEX_PATH)
            
            # 5. Update Document status in DB
            # We also need to update num_chunks and latency since we couldn't know it upfront
            # For simplicity with the given repository functions, we will just update status.
            # To be precise, we update the status field.
            await update_document_status(db, document_id, "indexed")
            
            # We should probably update num_chunks too, so we do it manually here:
            doc = await get_document(db, document_id)
            if doc:
                doc.num_chunks = num_chunks
                await db.commit()
            
            end_time = time.time()
            logger.info(f"Successfully processed {filename} in {end_time - start_time:.2f} seconds")
            
        except Exception as e:
            logger.error(f"Failed to process document {filename}: {e}")
            await update_document_status(db, document_id, "failed")


@router.post("")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db)
):
    """
    Upload and ingest a PDF document.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
        
    # Check file size (approximate by reading into memory or just saving and checking)
    # We will save it first to avoid keeping large files in memory
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    file_path = os.path.join(settings.UPLOAD_DIR, file.filename)
    
    with open(file_path, "wb") as f:
        f.write(await file.read())
        
    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
    if file_size_mb > settings.MAX_FILE_SIZE_MB:
        os.remove(file_path)
        raise HTTPException(status_code=400, detail=f"File exceeds maximum size of {settings.MAX_FILE_SIZE_MB}MB.")
        
    # Create DB record
    doc = await save_document(
        db=db,
        filename=file.filename,
        file_path=file_path,
        chunk_size=settings.CHUNK_SIZE_B,
        num_chunks=0,  # Will be updated by background task
        embedding_model=settings.EMBEDDING_MODEL,
        status="pending"
    )
    
    # Run ingestion in background
    background_tasks.add_task(process_document, doc.id, file_path, file.filename)
    
    return {
        "document_id": doc.id,
        "filename": doc.filename,
        "num_chunks": 0,
        "embedding_model": settings.EMBEDDING_MODEL,
        "latency_ms": 0.0
    }

@router.get("/{document_id}/status")
async def get_document_status(document_id: str, db: AsyncSession = Depends(get_db)):
    """
    Poll the ingestion status of a document.
    """
    doc = await get_document(db, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
        
    return {
        "document_id": doc.id,
        "filename": doc.filename,
        "status": doc.status,
        "num_chunks": doc.num_chunks
    }

@router.get("")
async def list_documents(page: int = 1, limit: int = 20, db: AsyncSession = Depends(get_db)):
    """
    List all ingested documents.
    """
    skip = (page - 1) * limit
    docs = await get_all_documents(db, skip=skip, limit=limit)
    return docs

@router.delete("/{document_id}")
async def remove_document(document_id: str, db: AsyncSession = Depends(get_db)):
    """
    Remove document record, chunks from FAISS, and file.
    """
    doc = await get_document(db, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
        
    # Delete from FAISS index
    # Note: FAISS doesn't easily support deletion from IndexFlatL2 without ID mapping.
    # We would have to rebuild the index without this document's chunks.
    # For now, we will rebuild the index from memory.
    vector_store = get_vector_store()
    
    indices_to_keep = [i for i, meta in enumerate(vector_store.metadata) if meta.get("document_id") != document_id]
    
    if len(indices_to_keep) < len(vector_store.chunks):
        new_chunks = [vector_store.chunks[i] for i in indices_to_keep]
        new_metadata = [vector_store.metadata[i] for i in indices_to_keep]
        
        # We need to re-embed or reconstruct embeddings. 
        # Since FAISS IndexFlatL2 doesn't store original vectors easily, we rebuild by re-embedding.
        # But wait, we can just use vector_store.index.reconstruct(i) to get the vector back!
        new_embeddings = []
        for i in indices_to_keep:
            new_embeddings.append(vector_store.index.reconstruct(i))
            
        import numpy as np
        if new_embeddings:
            new_embeddings = np.array(new_embeddings)
        else:
            new_embeddings = np.array([])
            
        vector_store.build_index(new_embeddings, new_chunks, new_metadata)
        vector_store.save_index(settings.FAISS_INDEX_PATH)
        logger.info(f"Rebuilt FAISS index after deleting document {document_id}")

    # Delete file
    if os.path.exists(doc.file_path):
        try:
            os.remove(doc.file_path)
        except Exception as e:
            logger.warning(f"Could not remove file {doc.file_path}: {e}")
            
    # Delete from DB
    await delete_document(db, document_id)
    
    return {"status": "deleted", "document_id": document_id}
