"""Search a Milvus collection through LangChain."""

import argparse

from langchain_milvus import Milvus

from model_providers import (
    bge_m3_model_online,
    milvus_collection,
    milvus_connection_args,
)


def build_vectorstore() -> Milvus:
    return Milvus(
        embedding_function=bge_m3_model_online(),
        connection_args=milvus_connection_args(),
        collection_name=milvus_collection(),
        index_params={"index_type": "FLAT", "metric_type": "COSINE"},
        consistency_level="Strong",
        drop_old=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a similarity search in Milvus.")
    parser.add_argument("--query", required=True)
    parser.add_argument("--limit", "-k", type=int, default=5)
    args = parser.parse_args()

    results = build_vectorstore().similarity_search_with_score(args.query, k=args.limit)
    for document, score in results:
        source = document.metadata.get("source", "unknown")
        print(f"* [SIM={score:.6f}] {source}: {document.page_content}")


if __name__ == "__main__":
    main()
