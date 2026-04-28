import logging
import time
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Depends
from fastapi.middleware.cors import CORSMiddleware

from config.settings import settings
from storage.database import create_all_tables
from retrieval.vector_store import get_vector_store
from ingestion.embedder import get_embedder
from api.middleware import get_api_key
from api.routes import ingest, query, benchmark, health

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup logic
    logger.info("Starting DocFlow QA...")
    
    # 1. Ensure data directories exist
    os.makedirs("data/uploads", exist_ok=True)
    os.makedirs("data/faiss_index", exist_ok=True)
    os.makedirs("data/logs", exist_ok=True)
    
    # 2. Create DB tables
    await create_all_tables()
    logger.info("Database tables initialized.")
    
    # 3. Load embedding model
    get_embedder()
    logger.info("Embedding model loaded.")
    
    # 4. Load FAISS index if exists
    vector_store = get_vector_store()
    vector_store.load_index(settings.FAISS_INDEX_PATH)
    logger.info("FAISS index loaded.")
    
    yield
    
    # Shutdown logic
    logger.info("Shutting down DocFlow QA...")
    vector_store.save_index(settings.FAISS_INDEX_PATH)
    logger.info("FAISS index saved.")

app = FastAPI(
    title="DocFlow QA",
    description="Scalable Intelligent Document Question-Answering Pipeline",
    version="1.0.0",
    lifespan=lifespan
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request Logging Middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = (time.time() - start_time) * 1000
    formatted_process_time = "{0:.2f}ms".format(process_time)
    logger.info(
        f"Method: {request.method} Path: {request.url.path} Status: {response.status_code} Latency: {formatted_process_time}"
    )
    return response

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Routes
app.include_router(health.router, prefix="/health", tags=["Health"])

# Secured Routes
app.include_router(
    ingest.router, 
    prefix="/api/v1/ingest", 
    tags=["Ingestion"],
    dependencies=[Depends(get_api_key)]
)
app.include_router(
    query.router, 
    prefix="/api/v1/query", 
    tags=["Query"],
    dependencies=[Depends(get_api_key)]
)
app.include_router(
    benchmark.router, 
    prefix="/api/v1/benchmark", 
    tags=["Benchmark"],
    dependencies=[Depends(get_api_key)]
)

# Serve Frontend
@app.get("/")
async def read_index():
    return FileResponse("static/index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
