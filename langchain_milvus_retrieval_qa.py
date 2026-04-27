"""Run a retrieval QA chain against Milvus through LangChain."""

import argparse

from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_milvus import Milvus

from model_providers import (
    bge_m3_model_online,
    deepseek_model_online,
    milvus_collection,
    milvus_connection_args,
)


PROMPT = PromptTemplate(
    template=(
        "Use the context to answer the question. If the context is insufficient, "
        "say that the available documents do not contain enough information.\n\n"
        "Context:\n{context}\n\nQuestion: {question}"
    ),
    input_variables=["context", "question"],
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
    parser = argparse.ArgumentParser(description="Ask one question with RetrievalQA.")
    parser.add_argument("--query", required=True)
    parser.add_argument("--limit", "-k", type=int, default=3)
    args = parser.parse_args()

    qa_chain = RetrievalQA.from_chain_type(
        llm=deepseek_model_online(),
        retriever=build_vectorstore().as_retriever(search_kwargs={"k": args.limit}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT},
    )
    response = qa_chain.invoke({"query": args.query})
    print(response["result"])
    print("\nSources:")
    for document in response["source_documents"]:
        print(f"- {document.metadata.get('source', 'unknown')}")


if __name__ == "__main__":
    main()
