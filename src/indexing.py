from pathlib import Path
from typing import List, Optional
from llama_index.core import Document, VectorStoreIndex, Settings, StorageContext, load_index_from_storage
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
import faiss

from .config import RAGConfig
from .data_loader import clean_storage


def setup_global_embedding(cfg: RAGConfig):
    Settings.embed_model = OllamaEmbedding(
        model_name=cfg.EMBEDDING_MODEL,
        base_url=cfg.OLLAMA_BASE_URL,
        ollama_additional_kwargs={"mirostat": 0}
    )
    print(f"Global Ollama embedding ayarlandı: {cfg.EMBEDDING_MODEL}")


def create_faiss_index(documents: List[Document], cfg: RAGConfig) -> Optional[VectorStoreIndex]:
    try:
        print(f" {len(documents)} doküman indeksleniyor...")
        faiss_index = faiss.IndexFlatIP(cfg.EMBEDDING_DIM)
        vector_store = FaissVectorStore(faiss_index=faiss_index)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            show_progress=True
        )

        Path(cfg.STORAGE_DIR).mkdir(parents=True, exist_ok=True)
        index.storage_context.persist(persist_dir=cfg.STORAGE_DIR)
        faiss.write_index(faiss_index, cfg.FAISS_INDEX_FILE)

        print(f" FAISS index ve storage kaydedildi: {cfg.STORAGE_DIR}")
        return index
    except Exception as e:
        print(f" İndeks oluşturma hatası: {e}")
        return None


def load_or_create_index(documents: List[Document], cfg: RAGConfig) -> Optional[VectorStoreIndex]:
    storage_dir = Path(cfg.STORAGE_DIR)
    faiss_file = Path(cfg.FAISS_INDEX_FILE)
    docstore_file = Path(cfg.DOCSTORE_FILE)

    setup_global_embedding(cfg)

    if storage_dir.exists() and faiss_file.exists() and docstore_file.exists():
        print("İndeks diskten yükleniyor...")
        try:
            faiss_index = faiss.read_index(cfg.FAISS_INDEX_FILE)
            vector_store = FaissVectorStore(faiss_index=faiss_index)
            storage_context = StorageContext.from_defaults(
                persist_dir=str(storage_dir),
                vector_store=vector_store
            )
            index = load_index_from_storage(storage_context=storage_context)
            print(" İndeks başarıyla yüklendi")
            return index
        except Exception as e:
            print(f"İndeks yüklenemedi: {e} — storage temizleniyor ve yeniden oluşturuluyor")
            clean_storage(str(storage_dir))

    return create_faiss_index(documents, cfg)