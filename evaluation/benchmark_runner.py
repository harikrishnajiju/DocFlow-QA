import time
import logging
import numpy as np
from typing import List, Dict, Any
from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import settings
from storage.repository import get_document, save_benchmark
from ingestion.pdf_loader import extract_text_from_pdf
from ingestion.chunker import chunk_by_tokens
from ingestion.embedder import get_embedder
from retrieval.vector_store import FAISSStore
from qa.llm_client import generate_answer
from qa.prompt_templates import QA_PROMPT
from evaluation.ragas_eval import evaluate_rag

logger = logging.getLogger(__name__)

async def run_benchmark(
    db: AsyncSession,
    document_id: str,
    questions: List[str],
    ground_truths: List[str]
) -> Dict[str, Any]:
    """
    Orchestrates the benchmark between two chunk sizes (256 and 512).
    """
    logger.info(f"Starting benchmark for document {document_id}")
    
    # 1. Get document info
    doc = await get_document(db, document_id)
    if not doc:
        raise ValueError(f"Document {document_id} not found")
        
    # 2. Extract text once
    text = extract_text_from_pdf(doc.file_path)
    
    results = {}
    chunk_sizes = [settings.CHUNK_SIZE_A, settings.CHUNK_SIZE_B]
    
    for size in chunk_sizes:
        logger.info(f"Running benchmark for chunk_size={size}")
        
        # a. Chunk
        chunks = chunk_by_tokens(text, size, settings.CHUNK_OVERLAP)
        
        # b. Embed
        embedder = get_embedder()
        embeddings = embedder.embed_chunks(chunks)
        
        # c. Build temporary index
        temp_store = FAISSStore(embedding_dim=embeddings.shape[1])
        metadata = [{"chunk_index": i, "chunk_size": size} for i in range(len(chunks))]
        temp_store.build_index(embeddings, chunks, metadata)
        
        # d. Run QA pipeline for each question
        answers = []
        contexts = []
        latencies = []
        
        for q in questions:
            start_q = time.time()
            
            # Retrieve
            q_emb = embedder.embed_chunks([q])[0]
            search_results = temp_store.search(q_emb, top_k=settings.TOP_K_RETRIEVAL)
            
            context_list = [r["text"] for r in search_results]
            context_text = "\n\n".join(context_list)
            
            # Answer
            prompt = QA_PROMPT.format(context=context_text, question=q)
            ans_text, _, _, _ = generate_answer(prompt)
            
            latencies.append((time.time() - start_q) * 1000)
            answers.append(ans_text)
            contexts.append(context_list)
            
        # e. Evaluate with Ragas
        ragas_scores = await evaluate_rag(
            questions=questions,
            answers=answers,
            contexts=contexts,
            ground_truths=ground_truths
        )
        
        avg_latency = sum(latencies) / len(latencies)
        
        # f. Store result
        results[f"chunk_{size}"] = {
            **ragas_scores,
            "avg_latency_ms": avg_latency
        }
        
        # g. Save to DB
        await save_benchmark(
            db=db,
            document_id=document_id,
            chunk_size=size,
            context_precision=ragas_scores["context_precision"],
            answer_relevancy=ragas_scores["answer_relevancy"],
            faithfulness=ragas_scores["faithfulness"],
            num_questions=len(questions)
        )
        
    # 3. Determine winner
    # Simple logic: higher sum of ragas scores wins
    score_a = sum([results[f"chunk_{chunk_sizes[0]}"][m] for m in ["faithfulness", "answer_relevancy", "context_precision"]])
    score_b = sum([results[f"chunk_{chunk_sizes[1]}"][m] for m in ["faithfulness", "answer_relevancy", "context_precision"]])
    
    winner_size = chunk_sizes[0] if score_a >= score_b else chunk_sizes[1]
    
    reasoning = (
        f"Chunk size {winner_size} performed better across Ragas metrics "
        f"({score_a if winner_size == chunk_sizes[0] else score_b:.2f} total vs "
        f"{score_b if winner_size == chunk_sizes[0] else score_a:.2f} total)."
    )
    
    return {
        **results,
        "winner": f"chunk_{winner_size}",
        "reasoning": reasoning
    }
