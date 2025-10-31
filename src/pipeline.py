from llama_index.core import VectorStoreIndex, Document
from typing import List

from .config import RAGConfig
from .llm_client import call_llm


class AgenticRAG:
    def __init__(self, index: VectorStoreIndex, cfg: RAGConfig):
        self.index = index
        self.cfg = cfg
        self.retriever = index.as_retriever(similarity_top_k=5)

    def retrieve_context(self, question: str, k: int = 5) -> List[Document]:
        return self.retriever.retrieve(question)

    def plan(self, question: str, contexts: List[Document]) -> str:
        print("  [2/3] Yanıt planlanıyor...")
        snippets = "\n---\n".join([c.get_content()[:600] for c in contexts])
        prompt = f"""Aşağıdaki bağlam parçaları verildi. Cevabı oluşturmak için kısa bir plan oluştur.

BAĞLAM:
{snippets}

SORU: {question}

Kısa PLAN (Maddeler halinde):"""
        return call_llm(prompt, self.cfg, max_tokens=150)

    def generate_answer(self, question: str, contexts: List[Document], plan: str) -> str:
        print("  [3/3] Nihai yanıt oluşturuluyor...")
        context_text = "\n---\n".join([c.get_content() for c in contexts])

        prompt = f"""Aşağıdaki bağlam ve planı kullanarak soruyu detaylıca cevapla.

BAĞLAM (Ana Kaynak):
{context_text}

PLAN (İzlenecek Adımlar):
{plan}

SORU: {question}

NİHAİ CEVAP:"""
        return call_llm(prompt, self.cfg, max_tokens=512)

    def run(self, question: str) -> str:
        print("\n[1/3] Belgeler getiriliyor...")
        contexts = self.retrieve_context(question)
        if not contexts:
            return "Maalesef uygun bir bilgi bulunamadı."

        plan = self.plan(question, contexts)
        return self.generate_answer(question, contexts, plan)