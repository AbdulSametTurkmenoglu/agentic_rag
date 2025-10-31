# Planlayıcı RAG Pipeline (Agentic RAG)

Bu proje, standart RAG (Retrieval-Augmented Generation) mimarisini bir "Ajan" (Agent) yaklaşımıyla geliştiren bir pipeline sunar.

Sistem, bir soruya doğrudan cevap vermek yerine, önce **Planla ve Uygula (Plan-and-Execute)** stratejisi izler. Bu, daha karmaşık ve yapılandırılmış cevaplar üretmeyi sağlar.

##  Mimari: Retrieve -> Plan -> Generate

Bu proje, daha akıllı bir RAG sistemi için 3 adımlı bir süreç kullanır:



1.  **Retrieve (Getir):** Soruya ilişkin en ilgili belgeler LlamaIndex/FAISS kullanılarak vektör veritabanından bulunur.
2.  **Plan (Planla):** LLM (Claude 3.5 Sonnet), bulunan belgeleri (bağlam) ve soruyu analiz eder. Cevabı oluşturmak için izlenecek adımları içeren bir **plan** oluşturur.
3.  **Generate (Uygula/Üret):** İkinci bir LLM çağrısı, hem orijinal belgeleri, hem soruyu, hem de oluşturulan **planı** kullanarak nihai, yapılandırılmış cevabı üretir.

##  Kullanılan Teknolojiler

* **LLM (Planning & Generation):** `Anthropic Claude 3.5 Sonnet`
* **Embedding Modeli:** `Ollama (nomic-embed-text)`
* **Vektör Veritabanı:** `FAISS`
* **Orkestrasyon:** `LlamaIndex`
* **Veri:** 42bin Haber (Türkçe haber metinleri)



##  Kurulum

### 1. Ön Gereksinimler
* **Ollama:** `nomic-embed-text` modelinin çalışması için gereklidir.
    ```bash
    ollama pull nomic-embed-text
    ```
* **Anthropic API Key:** Claude 3.5 Sonnet'i kullanmak için bir API anahtarı gereklidir.

### 2. Yerel Kurulum

1.  **Depoyu Klonlama:**
    ```bash
    git clone [https://github.com/AbdulSametTurkmenoglu/agentic_rag.git](https://github.com/AbdulSametTurkmenoglu/agentic_rag.git)
    cd planlayici_rag_pipeline
    ```

2.  **Veri Ekleme:**
    `42bin_haber/news` klasöründeki tüm `.txt` dosyalarınızı `data/veri/42bin_haber/news/` klasörüne kopyalayın.

3.  **Sanal Ortam ve Kütüphaneler:**
    ```bash
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    ```

4.  **.env Dosyası:**
    `.env.example` dosyasını `.env` olarak kopyalayın ve `ANTHROPIC_API_KEY`'inizi girin. `OLLAMA_BASE_URL`'in de doğru olduğundan emin olun.

##  Kullanım

Proje bir API sunucusu *değildir*. Çekirdek RAG mantığını test etmek için `run_test.py` script'ini çalıştırabilirsiniz.

```bash
python run_test.py
```

Script, `storage/` klasöründe bir index oluşturacak (veya varsa yükleyecek) ve ardından `test_queries` listesindeki soruları işleyecektir.

### Örnek Çıktı

Terminalde her soru için 3 adımlı süreci göreceksiniz:

```
================================================================================
 SORU: Türkiye ekonomisinde son gelişmeler neler?
================================================================================
[1/3] Belgeler getiriliyor...
  [2/3] Yanıt planlanıyor...
  [3/3] Nihai yanıt oluşturuluyor...

--------------------------------------------------------------------------------
 NİHAİ CEVAP:
(Plan doğrultusunda oluşturulmuş, yapılandırılmış cevap)
================================================================================
```