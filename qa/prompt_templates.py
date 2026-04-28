QA_PROMPT = """You are an expert document assistant. Your task is to provide accurate, concise, and helpful answers based ONLY on the provided context.

### Instructions:
1. Use the provided context to answer the question.
2. If the answer isn't explicitly in the context, but can be logically inferred from it, provide the inference.
3. If the context absolutely does not contain the answer, say: "I could not find this information in the provided documents."
4. Do not use any external knowledge.

### Context:
{context}

### Question:
{question}

### Answer:"""

SUMMARIZE_PROMPT = """Summarize the following document content in 3-5 key bullet points.

Content:
{text}

Summary:"""
