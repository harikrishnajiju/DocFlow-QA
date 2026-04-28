import fitz  # PyMuPDF
import re

class PDFLoadError(Exception):
    """Custom exception raised when a PDF cannot be loaded or read."""
    pass

def clean_text(text: str) -> str:
    """
    Clean extracted text by removing excessive whitespace and fixing line breaks.
    """
    # Replace multiple spaces with a single space
    text = re.sub(r' +', ' ', text)
    # Replace multiple newlines with a double newline to preserve paragraph breaks
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def extract_text_from_pdf(file_path: str) -> str:
    """
    Extracts and cleans text from all pages of a PDF document.
    Raises PDFLoadError if the PDF is encrypted, unreadable, or missing.
    """
    try:
        doc = fitz.open(file_path)
    except Exception as e:
        raise PDFLoadError(f"Failed to open PDF at {file_path}: {e}")

    if doc.is_encrypted:
        doc.close()
        raise PDFLoadError(f"Cannot read PDF at {file_path} because it is encrypted.")

    extracted_text = []
    
    try:
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text = page.get_text()
            if text:
                extracted_text.append(text)
    except Exception as e:
        doc.close()
        raise PDFLoadError(f"Error while reading pages of PDF at {file_path}: {e}")
    
    doc.close()

    if not extracted_text:
        return ""

    full_text = "\n\n".join(extracted_text)
    return clean_text(full_text)
