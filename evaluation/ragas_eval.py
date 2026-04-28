import logging
import os
import asyncio
import numpy as np
from typing import List, Dict
from functools import partial
from dotenv import load_dotenv

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
)
from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)

async def evaluate_rag(
    questions: List[str],
    answers: List[str],
    contexts: List[List[str]],
    ground_truths: List[str]
) -> Dict[str, float]:
    """
    Runs Ragas evaluation and correctly averages the results for each metric.
    Updated for Ragas 0.2.x EvaluationResult object compatibility.
    """
    logger.info(f"Starting Ragas evaluation for {len(questions)} questions...")
    
    data_dict = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }
    
    dataset = Dataset.from_dict(data_dict)
    
    try:
        eval_llm = ChatOpenAI(model="gpt-4o-mini", timeout=120)
        eval_embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

        loop = asyncio.get_event_loop()
        
        eval_func = partial(
            evaluate,
            dataset=dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
            ],
            llm=eval_llm,
            embeddings=eval_embeddings
        )
        
        logger.info("Executing Ragas.evaluate...")
        result = await loop.run_in_executor(None, eval_func)
        
        # In Ragas 0.2.x, result is an EvaluationResult object.
        # result["metric_name"] returns a list of scores for each row.
        def get_avg_score(metric_name):
            try:
                # Accessing via __getitem__ (result[metric_name]) returns the list of scores
                scores_list = result[metric_name]
                if isinstance(scores_list, list) or hasattr(scores_list, "__iter__"):
                    clean_vals = [v for v in scores_list if v is not None and not np.isnan(v)]
                    return float(np.mean(clean_vals)) if clean_vals else 0.0
                return float(scores_list)
            except Exception as e:
                logger.warning(f"Could not extract metric {metric_name}: {e}")
                return 0.0

        scores = {
            "faithfulness": get_avg_score("faithfulness"),
            "answer_relevancy": get_avg_score("answer_relevancy"),
            "context_precision": get_avg_score("context_precision")
        }
        
        logger.info(f"Ragas evaluation completed: {scores}")
        return scores
        
    except Exception as e:
        logger.error(f"Ragas evaluation failed: {e}")
        return {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_precision": 0.0
        }
