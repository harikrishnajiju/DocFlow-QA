import os
import httpx
import asyncio
from dotenv import load_dotenv

load_dotenv()

API_URL = "http://localhost:8000/api/v1/ingest"
API_KEY = os.getenv("API_KEY")

async def seed_documents(directory_path: str):
    """
    Uploads all PDFs from the given directory to the local DocFlow API.
    """
    if not os.path.exists(directory_path):
        print(f"Directory {directory_path} does not exist.")
        return

    if not API_KEY:
        print("API_KEY not found in environment. Please set it in .env")
        return

    async with httpx.AsyncClient(timeout=30.0) as client:
        for filename in os.listdir(directory_path):
            if filename.lower().endswith(".pdf"):
                file_path = os.path.join(directory_path, filename)
                print(f"Uploading {filename}...")
                
                with open(file_path, "rb") as f:
                    files = {"file": (filename, f, "application/pdf")}
                    headers = {"X-API-Key": API_KEY}
                    
                    try:
                        response = await client.post(API_URL, files=files, headers=headers)
                        if response.status_code == 200:
                            print(f"Successfully uploaded {filename}: {response.json()}")
                        else:
                            print(f"Failed to upload {filename}. Status: {response.status_code}, Detail: {response.text}")
                    except Exception as e:
                        print(f"Error uploading {filename}: {e}")

if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/uploads"
    asyncio.run(seed_documents(path))
