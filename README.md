# Milvus RAG Scripts

This folder contains small Python scripts for testing Milvus, LangChain, and simple RAG workflows. It does not include source documents, generated answers, or Milvus persistence data.

## Setup

Install the base dependencies:

```bash
uv sync
```

Install optional local-model scripts:

```bash
uv sync --extra local-llm
```

Install optional PDF parsing support:

```bash
uv sync --extra pdf
```

Create a local environment file from the example and fill in the keys you need:

```bash
cp .env.example .env
```

The scripts read these variables when present:

- `DEEPSEEK_API_KEY`
- `SILICONFLOW_API_KEY`
- `MILVUS_URI`
- `MILVUS_TOKEN`
- `MILVUS_DB_NAME`
- `MILVUS_COLLECTION`

## Start Milvus

Run from this folder:

```bash
docker compose up -d
```

Milvus data is stored under `volumes/` when the stack is running. That directory is ignored and should be treated as disposable local state.

## Source Files

### Shared Configuration

- `model_providers.py`: shared helpers for online chat models, embedding models, and Milvus connection settings. It reads API keys and Milvus settings from environment variables.

### LangChain Basics

- `langchain_chat_history.py`: runs a two-turn conversation using LangChain in-memory message history.

  ```bash
  uv run python langchain_chat_history.py
  ```

- `langchain_structured_output.py`: extracts a structured API-like record from a text file using a local Ollama model.

  ```bash
  uv run python langchain_structured_output.py --input-file data/example.txt
  ```

- `langchain_tool_calling.py`: asks a local Ollama model to call a small multiply tool.

  ```bash
  uv run python langchain_tool_calling.py --a 999 --b 997
  ```

### LangChain + Milvus

- `langchain_milvus_ingest_xml.py`: reads XML files from a directory and inserts them into the configured Milvus collection.

  ```bash
  uv run python langchain_milvus_ingest_xml.py --input-dir data/xml
  ```

- `langchain_milvus_search.py`: runs a similarity search against the configured Milvus collection.

  ```bash
  uv run python langchain_milvus_search.py --query "sample question"
  ```

- `langchain_milvus_retrieval_qa.py`: runs a LangChain `RetrievalQA` chain using Milvus as the retriever.

  ```bash
  uv run python langchain_milvus_retrieval_qa.py --query "sample question"
  ```

### Milvus and RAG Entrypoints

- `milvus_rag_answer_once.py`: reads `Question` and `OutputPath` from a JSON file, retrieves Milvus context, asks the chat model, and writes the answer.

  ```bash
  uv run python milvus_rag_answer_once.py -f test.json
  ```

- `pymilvus_collection_search.py`: creates a tiny sample collection directly with `pymilvus` and searches it using Ollama embeddings.

  ```bash
  uv run python pymilvus_collection_search.py --query "How should I test a script?"
  ```

### Data Processing Utilities

- `rename_xml_files.py`: renames XML files in a directory to `0.xml`, `1.xml`, and so on.

  ```bash
  uv run python rename_xml_files.py --directory data/xml
  ```

- `pdf_partition.py`: partitions a PDF into structured elements with `unstructured`.

  ```bash
  uv run python pdf_partition.py --file data/sample.pdf --output-dir extracted_data
  ```

## Sample JSON Format

```json
{
  "Question": "How do I initialize a sample client in this fictional API?",
  "OutputPath": "outputs/answer.txt"
}
```

Relative output paths are resolved from this folder.
