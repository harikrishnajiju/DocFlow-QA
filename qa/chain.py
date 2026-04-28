import time
import logging
from typing import Dict, Any, Optional
from sqlalchemy.ext.asyncio import AsyncSession

from qa.prompt_templates import QA_PROMPT
from retrieval.retriever import retrieve
from qa.llm_client import generate_answer
from storage.repository import log_query
from config.settings import settings

logger = logging.getLogger(__name__)

async def answer_question(
    question: str, 
    document_id: Optional[str] = None,
    top_k: int = 5,
    db: Optional[AsyncSession] = None
) -> Dict[str, Any]:
    """
    Retrieves context and generates an answer using the LLM client.
    Logs the query to the database if db session is provided.
    """
    start_time = time.time()
    
    # 1. Retrieve chunks
    source_chunks = retrieve(question, top_k=top_k, document_id=document_id)
    
    # 2. Prepare context
    context_text = "\n\n".join([chunk["text"] for chunk in source_chunks])
    if not context_text:
        context_text = "No relevant documents found."
        
    prompt = QA_PROMPT.format(context=context_text, question=question)
    
    # 3. Generate answer
    answer, input_tokens, output_tokens, model_used = generate_answer(prompt)
    
    end_time = time.time()
    latency_ms = (end_time - start_time) * 1000
    
    # We infer chunk size used from the first chunk, or default
    chunk_size_used = source_chunks[0]["metadata"].get("chunk_size", 0) if source_chunks else 0
    
    # 4. Log to DB
    if db:
        try:
            await log_query(
                db=db,
                question=question,
                answer=answer,
                retrieved_chunks=source_chunks,
                llm_model=model_used,
                latency_ms=latency_ms,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                chunk_size_used=chunk_size_used,
                document_id=document_id
            )
        except Exception as e:
            logger.error(f"Failed to log query to database: {e}")
            
    return {
        "question": question,
        "answer": answer,
        "source_chunks": source_chunks,
        "latency_ms": latency_ms,
        "tokens_used": {
            "input": input_tokens,
            "output": output_tokens
        },
        "model_used": model_used
    }
