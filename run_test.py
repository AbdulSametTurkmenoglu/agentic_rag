import sys
from src.config import RAGConfig
from src.data_loader import load_and_prepare_documents_v2
from src.indexing import load_or_create_index
from src.pipeline import AgenticRAG


def main():
    try:
        cfg = RAGConfig()
    except EnvironmentError as e:
        print(f"Hata: {e}")
        print(".env dosyasını kontrol edin. ANTHROPIC_API_KEY gerekli.")
        sys.exit(1)

    print(" Agentic RAG v2 (Plan-and-Execute) başlatılıyor")

    documents = load_and_prepare_documents_v2(base_path="data/veri/42bin_haber/news")
    if not documents:
        print(" Belge yüklenemedi. 'data/veri/42bin_haber/news' klasörünü kontrol edin.")
        return

    index = load_or_create_index(documents, cfg)
    if not index:
        print(" Index oluşturulamadı")
        return

    agent = AgenticRAG(index, cfg)

    test_queries = [
        "Son futbol transfer haberleri hakkında bilgi ver",
        "Türkiye ekonomisinde son gelişmeler neler?",
        "Yapay zeka alanındaki önemli konferanslar hangileri?"
    ]

    for q in test_queries:
        print("\n" + "=" * 80)
        print(f" SORU: {q}")
        print("=" * 80)

        answer = agent.run(q)

        print("\n" + "-" * 80)
        print(" NİHAİ CEVAP:")
        print(answer[:1500] + "...")
        print("=" * 80 + "\n")


if __name__ == "__main__":
    main()