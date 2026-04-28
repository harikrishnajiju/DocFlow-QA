import os
import logging
import asyncio
from dotenv import load_dotenv
from ragas import evaluate
from ragas.metrics import faithfulness
from datasets import Dataset
from langchain_openai import ChatOpenAI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
load_dotenv()

async def run_diagnostic():
    logger.info("Starting Ragas 0.2.x diagnostic...")
    
    data = {
        "question": ["Is the sky blue?"],
        "answer": ["Yes, the sky is blue."],
        "contexts": [["The sky appears blue due to Rayleigh scattering."]],
        "ground_truth": ["Yes"]
    }
    dataset = Dataset.from_dict(data)
    
    try:
        # In 0.2.x, you can still pass llm
        llm = ChatOpenAI(model="gpt-4o-mini")
        
        logger.info("Calling evaluate...")
        result = evaluate(
            dataset,
            metrics=[faithfulness],
            llm=llm
        )
        logger.info(f"Diagnostic Success! Result: {result}")
    except Exception as e:
        logger.error(f"Diagnostic Failed: {e}")

if __name__ == "__main__":
    asyncio.run(run_diagnostic())
