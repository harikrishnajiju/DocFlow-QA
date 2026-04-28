from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings, loaded from environment variables.
    """
    OPENAI_API_KEY: str
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    CHUNK_SIZE_A: int = 256
    CHUNK_SIZE_B: int = 512
    CHUNK_OVERLAP: int = 50
    TOP_K_RETRIEVAL: int = 5
    FAISS_INDEX_PATH: str = "data/faiss_index"
    UPLOAD_DIR: str = "data/uploads"
    DATABASE_URL: str = "sqlite+aiosqlite:///data/logs/docflow.db"
    API_KEY: str
    MAX_FILE_SIZE_MB: int = 50
    LOG_LEVEL: str = "INFO"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
