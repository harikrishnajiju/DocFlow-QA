from typing import Optional, List, Dict, Any
from sqlalchemy import select, desc
from sqlalchemy.ext.asyncio import AsyncSession

from storage.models import Document, QueryLog, BenchmarkRun


async def log_query(
    db: AsyncSession,
    question: str,
    answer: str,
    retrieved_chunks: List[Dict[str, Any]],
    llm_model: str,
    latency_ms: float,
    input_tokens: int,
    output_tokens: int,
    chunk_size_used: int,
    document_id: Optional[str] = None
) -> QueryLog:
    """
    Insert a QueryLog row.
    """
    new_log = QueryLog(
        document_id=document_id,
        question=question,
        answer=answer,
        retrieved_chunks=retrieved_chunks,
        llm_model=llm_model,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        chunk_size_used=chunk_size_used
    )
    db.add(new_log)
    await db.commit()
    await db.refresh(new_log)
    return new_log


async def save_document(
    db: AsyncSession,
    filename: str,
    file_path: str,
    chunk_size: int,
    num_chunks: int,
    embedding_model: str,
    status: str = "pending"
) -> Document:
    """
    Insert a Document row.
    """
    new_doc = Document(
        filename=filename,
        file_path=file_path,
        chunk_size=chunk_size,
        num_chunks=num_chunks,
        embedding_model=embedding_model,
        status=status
    )
    db.add(new_doc)
    await db.commit()
    await db.refresh(new_doc)
    return new_doc


async def update_document_status(
    db: AsyncSession,
    document_id: str,
    status: str
) -> Optional[Document]:
    """
    Update the status field of a Document.
    """
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if doc:
        doc.status = status
        await db.commit()
        await db.refresh(doc)
    return doc


async def get_document(
    db: AsyncSession,
    document_id: str
) -> Optional[Document]:
    """
    Get a document by ID.
    """
    result = await db.execute(select(Document).where(Document.id == document_id))
    return result.scalar_one_or_none()

async def get_all_documents(
    db: AsyncSession,
    skip: int = 0,
    limit: int = 20
) -> List[Document]:
    """
    Get all documents with pagination.
    """
    result = await db.execute(select(Document).order_by(desc(Document.uploaded_at)).offset(skip).limit(limit))
    return list(result.scalars().all())


async def delete_document(
    db: AsyncSession,
    document_id: str
) -> bool:
    """
    Delete a document from DB.
    """
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if doc:
        await db.delete(doc)
        await db.commit()
        return True
    return False


async def save_benchmark(
    db: AsyncSession,
    document_id: str,
    chunk_size: int,
    context_precision: float,
    answer_relevancy: float,
    faithfulness: float,
    num_questions: int
) -> BenchmarkRun:
    """
    Insert a BenchmarkRun row.
    """
    new_benchmark = BenchmarkRun(
        document_id=document_id,
        chunk_size=chunk_size,
        context_precision=context_precision,
        answer_relevancy=answer_relevancy,
        faithfulness=faithfulness,
        num_questions=num_questions
    )
    db.add(new_benchmark)
    await db.commit()
    await db.refresh(new_benchmark)
    return new_benchmark


async def get_query_history(
    db: AsyncSession,
    document_id: Optional[str] = None,
    skip: int = 0,
    limit: int = 20
) -> List[QueryLog]:
    """
    Retrieve paginated query logs.
    """
    query = select(QueryLog).order_by(desc(QueryLog.created_at))
    if document_id:
        query = query.where(QueryLog.document_id == document_id)
    
    query = query.offset(skip).limit(limit)
    result = await db.execute(query)
    return list(result.scalars().all())


async def get_benchmark_results(
    db: AsyncSession,
    document_id: str
) -> List[BenchmarkRun]:
    """
    Retrieve all benchmarks for a document.
    """
    query = select(BenchmarkRun).where(BenchmarkRun.document_id == document_id).order_by(desc(BenchmarkRun.created_at))
    result = await db.execute(query)
    return list(result.scalars().all())
