"""Shared model and Milvus configuration helpers."""

import os

from langchain_openai import ChatOpenAI, OpenAIEmbeddings


def require_env(name: str) -> str:
    """Return an environment variable or raise a clear configuration error."""
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def deepseek_model_online() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        temperature=float(os.getenv("DEEPSEEK_TEMPERATURE", "0.2")),
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
        api_key=require_env("DEEPSEEK_API_KEY"),
    )


def bge_m3_model_online() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=os.getenv("SILICONFLOW_EMBEDDING_MODEL", "BAAI/bge-m3"),
        base_url=os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"),
        api_key=require_env("SILICONFLOW_API_KEY"),
    )


def milvus_uri() -> str:
    return os.getenv("MILVUS_URI", "http://localhost:19530")


def milvus_collection() -> str:
    return os.getenv("MILVUS_COLLECTION", "sample_docs")


def milvus_connection_args() -> dict[str, str]:
    return {
        "uri": milvus_uri(),
        "token": os.getenv("MILVUS_TOKEN", "root:Milvus"),
        "db_name": os.getenv("MILVUS_DB_NAME", "default"),
    }
