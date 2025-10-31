# Agentic RAG Pipeline (Planner RAG)

An advanced RAG (Retrieval-Augmented Generation) pipeline that implements an "Agent" approach using a **Plan-and-Execute** strategy. Instead of directly answering questions, the system first creates a plan, enabling more complex and structured responses.

##  Architecture: Retrieve → Plan → Generate

This project uses a 3-step intelligent RAG process:

1. **Retrieve**: Finds the most relevant documents for the query using LlamaIndex/FAISS vector database
2. **Plan**: LLM (Claude 3.5 Sonnet) analyzes retrieved documents and the query, then creates a **plan** outlining steps to construct the answer
3. **Generate**: A second LLM call uses the original documents, query, and **plan** to produce the final structured answer

##  Technology Stack

- **LLM (Planning & Generation)**: Anthropic Claude 3.5 Sonnet
- **Embedding Model**: Ollama (nomic-embed-text)
- **Vector Database**: FAISS
- **Orchestration**: LlamaIndex
- **Dataset**: 42K Turkish News Articles

##  Prerequisites

- **Ollama**: Required for `nomic-embed-text` embedding model
- **Anthropic API Key**: Required for Claude 3.5 Sonnet
- Python 3.8+

##  Installation

**Install Ollama embedding model:**
```bash
ollama pull nomic-embed-text
```

**Clone and setup:**
```bash
# Clone the repository
git clone https://github.com/AbdulSametTurkmenoglu/agentic_rag.git
cd planlayici_rag_pipeline

# Add your data
# Copy all .txt files from 42bin_haber/news to data/veri/42bin_haber/news/

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .\.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Setup environment variables
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
# Verify OLLAMA_BASE_URL is correct
```

##  Usage

This project is not an API server. Test the core RAG logic using the test script:
```bash
python run_test.py
```

The script will:
- Create or load an index in the `storage/` directory
- Process queries from the `test_queries` list

### Sample Output

You'll see the 3-step process for each question in the terminal:
```
================================================================================
 QUESTION: What are the recent developments in Turkey's economy?
================================================================================
[1/3] Retrieving documents...
  [2/3] Planning response...
  [3/3] Generating final answer...
--------------------------------------------------------------------------------
 FINAL ANSWER:
(Structured answer generated according to the plan)
================================================================================
```



##  How It Works

1. **Document Retrieval**: Query is embedded and similar documents are retrieved from FAISS
2. **Planning Phase**: LLM analyzes context and creates a structured plan with steps
3. **Generation Phase**: LLM follows the plan to generate a comprehensive, well-structured answer

This approach provides:
- More structured and organized responses
- Better handling of complex queries
- Improved reasoning transparency
- Higher quality answers for multi-faceted questions

