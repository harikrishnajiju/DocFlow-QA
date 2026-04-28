from typing import List, Dict, Any
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from storage.database import get_db
from storage.repository import get_benchmark_results

# We will implement this in evaluation.benchmark_runner
from evaluation.benchmark_runner import run_benchmark

router = APIRouter()

class BenchmarkRequest(BaseModel):
    document_id: str
    questions: List[str]
    ground_truths: List[str]

@router.post("")
async def start_benchmark(
    request: BenchmarkRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Run the benchmark process on a document for two different chunk sizes.
    Returns comparison results and saves to the database.
    """
    if len(request.questions) != len(request.ground_truths):
        raise HTTPException(
            status_code=400, 
            detail="Length of questions and ground_truths must be equal."
        )
        
    if not request.questions:
        raise HTTPException(
            status_code=400,
            detail="At least one question is required."
        )
        
    try:
        # Run benchmark (this will internally save the BenchmarkRun rows)
        results = await run_benchmark(
            db=db,
            document_id=request.document_id,
            questions=request.questions,
            ground_truths=request.ground_truths
        )
        return results
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Benchmark failed: {str(e)}")

@router.get("/{document_id}")
async def get_benchmarks_for_document(
    document_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Returns all benchmark runs for a given document.
    """
    results = await get_benchmark_results(db, document_id)
    return results
