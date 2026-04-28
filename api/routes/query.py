from typing import Optional, List, Dict, Any
from datetime import datetime
from fastapi import APIRouter, Depends, Query as FastApiQuery
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from storage.database import get_db
from storage.repository import get_query_history
from qa.chain import answer_question

router = APIRouter()

class QueryRequest(BaseModel):
    question: str
    document_id: Optional[str] = None
    top_k: int = 5
    include_sources: bool = True

class SourceChunk(BaseModel):
    text: str
    score: float
    document: str
    chunk_index: int

class TokenUsage(BaseModel):
    input: int
    output: int

class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: Optional[List[SourceChunk]] = None
    model_used: str
    latency_ms: float
    tokens: TokenUsage

@router.post("", response_model=QueryResponse)
async def submit_query(
    request: QueryRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Submit a question to be answered using the ingested documents.
    """
    result = await answer_question(
        question=request.question,
        document_id=request.document_id,
        top_k=request.top_k,
        db=db
    )
    
    response = QueryResponse(
        question=result["question"],
        answer=result["answer"],
        model_used=result["model_used"],
        latency_ms=result["latency_ms"],
        tokens=TokenUsage(**result["tokens_used"])
    )
    
    if request.include_sources:
        sources = []
        for chunk in result["source_chunks"]:
            meta = chunk["metadata"]
            sources.append(SourceChunk(
                text=chunk["text"],
                score=chunk["score"],
                document=meta.get("filename", "unknown"),
                chunk_index=meta.get("chunk_index", 0)
            ))
        response.sources = sources
        
    return response

@router.get("/history")
async def get_history(
    document_id: Optional[str] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    page: int = 1,
    limit: int = 20,
    db: AsyncSession = Depends(get_db)
):
    """
    Retrieve query history. 
    Note: start_date and end_date filtering is left as an extension for the repository.
    """
    skip = (page - 1) * limit
    
    # We pass document_id to repository. 
    # For date filtering, it could be added to the repository method if needed.
    history = await get_query_history(
        db=db, 
        document_id=document_id,
        skip=skip,
        limit=limit
    )
    
    return history
