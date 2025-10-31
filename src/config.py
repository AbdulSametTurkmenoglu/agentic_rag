import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class RAGConfig:
    EMBEDDING_MODEL: str = "nomic-embed-text:latest"
    EMBEDDING_DIM: int = 768
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    LLM_PROVIDER: str = "anthropic"
    LLM_MODEL: str = "claude-3-5-sonnet-20240620"  # Kodunuzdaki '2025' tarihli model yerine güncel bir model
    TEMPERATURE: float = 0.3

    STORAGE_DIR: str = "./storage"
    FAISS_INDEX_FILE: str = "./storage/faiss_index.faiss"
    DOCSTORE_FILE: str = "./storage/docstore.json"

    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY")

    def __post_init__(self):
        if not self.ANTHROPIC_API_KEY:
            raise EnvironmentError("ANTHROPIC_API_KEY .env dosyasında bulunamadı")
        print(f"RAGConfig yüklendi. LLM: {self.LLM_MODEL}")