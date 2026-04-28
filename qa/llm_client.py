import logging
import json
import httpx
from typing import Tuple
from fastapi import HTTPException
from openai import OpenAI
from config.settings import settings

logger = logging.getLogger(__name__)

# Initialize OpenAI client if key is available
openai_client = None
if settings.OPENAI_API_KEY and settings.OPENAI_API_KEY != "your_openai_api_key_here":
    try:
        openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
    except Exception as e:
        logger.warning(f"Failed to initialize OpenAI client: {e}")

def generate_answer_openai(prompt: str) -> Tuple[str, int, int, str]:
    """
    Generate answer using OpenAI.
    """
    if not openai_client:
        raise ValueError("OpenAI client not initialized")
        
    model = "gpt-4o"
    response = openai_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0
    )
    
    answer = response.choices[0].message.content
    input_tokens = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens
    
    return answer, input_tokens, output_tokens, model

def generate_answer_ollama(prompt: str) -> Tuple[str, int, int, str]:
    """
    Generate answer using Ollama API.
    """
    url = f"{settings.OLLAMA_BASE_URL}/api/generate"
    model = settings.OLLAMA_MODEL
    
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0
        }
    }
    
    try:
        response = httpx.post(url, json=payload, timeout=60.0)
        response.raise_for_status()
        data = response.json()
        
        answer = data.get("response", "")
        # Ollama provides prompt_eval_count and eval_count
        input_tokens = data.get("prompt_eval_count", 0)
        output_tokens = data.get("eval_count", 0)
        
        return answer, input_tokens, output_tokens, model
    except Exception as e:
        logger.error(f"Ollama fallback failed: {e}")
        raise ValueError(f"Ollama generation failed: {e}")

def generate_answer(prompt: str) -> Tuple[str, int, int, str]:
    """
    Generate answer with OpenAI, fallback to Ollama.
    Returns: (answer_text, input_tokens, output_tokens, model_used)
    """
    if openai_client:
        try:
            return generate_answer_openai(prompt)
        except Exception as e:
            logger.warning(f"OpenAI generation failed, falling back to Ollama: {e}")
    
    try:
        return generate_answer_ollama(prompt)
    except Exception as e:
        logger.error("Both primary (OpenAI) and fallback (Ollama) LLMs failed.")
        raise HTTPException(status_code=503, detail="Service Unavailable: LLM backend not reachable.")
