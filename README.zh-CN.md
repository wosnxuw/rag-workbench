# Milvus RAG 脚本

这个目录包含一组用于测试 Milvus、LangChain 和简单 RAG 流程的 Python 脚本。目录中不包含原始业务文档、生成回答或 Milvus 持久化数据。

## 环境准备

安装基础依赖：

```bash
uv sync
```

安装本地模型相关脚本的可选依赖：

```bash
uv sync --extra local-llm
```

安装 PDF 解析的可选依赖：

```bash
uv sync --extra pdf
```

从示例文件创建本地环境变量文件，并填写需要的密钥：

```bash
cp .env.example .env
```

脚本会读取以下环境变量：

- `DEEPSEEK_API_KEY`
- `SILICONFLOW_API_KEY`
- `MILVUS_URI`
- `MILVUS_TOKEN`
- `MILVUS_DB_NAME`
- `MILVUS_COLLECTION`

## 启动 Milvus

在当前目录运行：

```bash
docker compose up -d
```

Milvus 运行时会把数据写到 `volumes/` 目录。该目录已被忽略，应视为可丢弃的本地状态。

## 源文件说明

### 公共配置

- `model_providers.py`：在线聊天模型、嵌入模型和 Milvus 连接配置的公共辅助函数。API key 和 Milvus 配置都从环境变量读取。

### LangChain 基础能力

- `langchain_chat_history.py`：使用 LangChain 的内存消息历史运行一个两轮对话。

  ```bash
  uv run python langchain_chat_history.py
  ```

- `langchain_structured_output.py`：使用本地 Ollama 模型，从文本文件中抽取类似 API 信息的结构化记录。

  ```bash
  uv run python langchain_structured_output.py --input-file data/example.txt
  ```

- `langchain_tool_calling.py`：让本地 Ollama 模型调用一个简单的乘法工具。

  ```bash
  uv run python langchain_tool_calling.py --a 999 --b 997
  ```

### LangChain + Milvus

- `langchain_milvus_ingest_xml.py`：读取目录中的 XML 文件，并写入配置好的 Milvus collection。

  ```bash
  uv run python langchain_milvus_ingest_xml.py --input-dir data/xml
  ```

- `langchain_milvus_search.py`：在配置好的 Milvus collection 中执行相似度搜索。

  ```bash
  uv run python langchain_milvus_search.py --query "sample question"
  ```

- `langchain_milvus_retrieval_qa.py`：使用 Milvus 作为 retriever，运行 LangChain 的 `RetrievalQA` 链。

  ```bash
  uv run python langchain_milvus_retrieval_qa.py --query "sample question"
  ```

### Milvus 和 RAG 入口

- `milvus_rag_answer_once.py`：从 JSON 文件读取 `Question` 和 `OutputPath`，检索 Milvus 上下文，调用聊天模型并写出回答。

  ```bash
  uv run python milvus_rag_answer_once.py -f test.json
  ```

- `pymilvus_collection_search.py`：直接使用 `pymilvus` 创建一个很小的示例 collection，并使用 Ollama embeddings 搜索。

  ```bash
  uv run python pymilvus_collection_search.py --query "How should I test a script?"
  ```

### 数据处理工具

- `rename_xml_files.py`：把指定目录中的 XML 文件重命名为 `0.xml`、`1.xml` 等连续编号。

  ```bash
  uv run python rename_xml_files.py --directory data/xml
  ```

- `pdf_partition.py`：使用 `unstructured` 将 PDF 拆分为结构化元素。

  ```bash
  uv run python pdf_partition.py --file data/sample.pdf --output-dir extracted_data
  ```

## 示例 JSON 格式

```json
{
  "Question": "How do I initialize a sample client in this fictional API?",
  "OutputPath": "outputs/answer.txt"
}
```

相对输出路径会以当前目录为基准解析。
