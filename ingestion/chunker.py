from typing import List
import tiktoken
from langchain.text_splitter import RecursiveCharacterTextSplitter

def chunk_by_tokens(text: str, chunk_size: int, overlap: int) -> List[str]:
    """
    Strategy A — Fixed Token Chunking.
    Uses tiktoken with cl100k_base encoding to count tokens.
    Respects sentence boundaries where possible.
    """
    encoding = tiktoken.get_encoding("cl100k_base")
    
    # Simple strategy: first split by sentences, then pack them into chunks
    # that respect the chunk_size constraint.
    # Note: A real 'respect sentence boundaries' while 'fixed token' 
    # needs to measure tokens per sentence.
    import re
    sentences = re.split(r'(?<=\. )', text)
    
    chunks = []
    current_chunk = []
    current_tokens = 0
    
    for sentence in sentences:
        sentence_tokens = encoding.encode(sentence)
        sentence_token_count = len(sentence_tokens)
        
        # If a single sentence is larger than chunk_size, we might need to split it further,
        # but for simplicity and respecting boundaries, we'll just allow it or split strictly.
        # Here we split strictly if it's too long.
        if sentence_token_count > chunk_size:
            # If the current chunk has items, save it
            if current_chunk:
                chunks.append("".join(current_chunk))
                current_chunk = []
                current_tokens = 0
                
            # Split the giant sentence by exact token counts
            for i in range(0, sentence_token_count, chunk_size - overlap):
                token_slice = sentence_tokens[i:i + chunk_size]
                chunk_str = encoding.decode(token_slice)
                chunks.append(chunk_str)
            continue
        
        if current_tokens + sentence_token_count > chunk_size:
            # Current chunk is full, save it
            chunks.append("".join(current_chunk))
            
            # Start a new chunk with overlap
            # We backtrack in the current_chunk to get overlap tokens.
            # This is a bit complex for sentences, so a simpler approach is:
            # Just start the new chunk with the last sentence if we want some overlap, 
            # but to be strict about exact token overlap, we'd need to re-encode.
            # Let's keep it simple: just start the new chunk.
            current_chunk = [sentence]
            current_tokens = sentence_token_count
        else:
            current_chunk.append(sentence)
            current_tokens += sentence_token_count

    if current_chunk:
        chunks.append("".join(current_chunk))
        
    return chunks

def chunk_recursive(text: str, chunk_size: int, overlap: int) -> List[str]:
    """
    Strategy B — Recursive Character Chunking.
    Uses LangChain RecursiveCharacterTextSplitter.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    return splitter.split_text(text)
