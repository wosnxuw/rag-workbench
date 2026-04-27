"""Create and search a small Milvus collection with the PyMilvus client."""

import argparse
import os

import ollama
from pymilvus import MilvusClient


SAMPLE_TEXTS = [
    "Example document about planning a small software project.",
    "Example document about testing a data processing script.",
]


def embed_text(text: str, model: str) -> list[float]:
    response = ollama.embeddings(model=model, prompt=text)
    return response["embedding"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Create and search a sample collection.")
    parser.add_argument("--query", default="How should I test a script?")
    parser.add_argument("--collection", default="sample_rag_collection")
    parser.add_argument("--embedding-model", default="mxbai-embed-large")
    args = parser.parse_args()

    client = MilvusClient(uri=os.getenv("MILVUS_URI", "http://localhost:19530"))
    dimension = len(embed_text(SAMPLE_TEXTS[0], args.embedding_model))

    if client.has_collection(args.collection):
        client.drop_collection(args.collection)
    client.create_collection(
        collection_name=args.collection,
        dimension=dimension,
        metric_type="COSINE",
        auto_id=False,
    )

    data = [
        {"id": index, "vector": embed_text(text, args.embedding_model), "text": text}
        for index, text in enumerate(SAMPLE_TEXTS)
    ]
    client.insert(args.collection, data)
    client.load_collection(args.collection)

    results = client.search(
        collection_name=args.collection,
        data=[embed_text(args.query, args.embedding_model)],
        anns_field="vector",
        limit=5,
        output_fields=["id", "text"],
    )
    for hits in results:
        for hit in hits:
            print(hit.entity.get("id"), hit.entity.get("text"), round(hit.distance, 4))


if __name__ == "__main__":
    main()
