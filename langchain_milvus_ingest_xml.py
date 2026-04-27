"""Ingest XML files into a Milvus collection through LangChain."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
from uuid import uuid4

from langchain_core.documents import Document
from langchain_milvus import Milvus

from model_providers import (
    bge_m3_model_online,
    milvus_collection,
    milvus_connection_args,
)


def parse_xml_title(xml_path: Path) -> str:
    root = ET.parse(xml_path).getroot()
    title = root.findtext("Name")
    return title.strip() if title and title.strip() else xml_path.stem


def process_xml_files(directory_path: Path) -> list[Document]:
    documents: list[Document] = []
    for xml_path in sorted(directory_path.glob("*.xml")):
        content = xml_path.read_text(encoding="utf-8")
        documents.append(
            Document(
                page_content=parse_xml_title(xml_path),
                metadata={"source": xml_path.name, "file_text": content},
            )
        )
    return documents


def chunk_list(items: list[Document], size: int) -> list[list[Document]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def build_vectorstore(drop_old: bool) -> Milvus:
    return Milvus(
        embedding_function=bge_m3_model_online(),
        connection_args=milvus_connection_args(),
        collection_name=milvus_collection(),
        index_params={"index_type": "FLAT", "metric_type": "COSINE"},
        consistency_level="Strong",
        drop_old=drop_old,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest XML files into Milvus.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/xml"))
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--keep-existing", action="store_true")
    args = parser.parse_args()

    input_dir = args.input_dir.expanduser().resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")

    documents = process_xml_files(input_dir)
    if not documents:
        print(f"No XML files found in {input_dir}")
        return

    vectorstore = build_vectorstore(drop_old=not args.keep_existing)
    for chunk in chunk_list(documents, args.batch_size):
        ids = [str(uuid4()) for _ in chunk]
        vectorstore.add_documents(documents=chunk, ids=ids)
    print(f"Ingested {len(documents)} XML files into collection '{milvus_collection()}'.")


if __name__ == "__main__":
    main()
