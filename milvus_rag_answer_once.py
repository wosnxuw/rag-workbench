"""Answer one JSON-specified question with retrieved Milvus context."""

import argparse
import json
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_milvus import Milvus

from model_providers import (
    bge_m3_model_online,
    deepseek_model_online,
    milvus_collection,
    milvus_connection_args,
)

PROJECT_DIR = Path(__file__).resolve().parent


def parse_json(json_filepath: Path) -> tuple[str, Path]:
    data = json.loads(json_filepath.read_text(encoding="utf-8"))
    question = data["Question"]
    output_path = Path(data["OutputPath"])
    if not output_path.is_absolute():
        output_path = PROJECT_DIR / output_path
    return question, output_path


def build_vectorstore() -> Milvus:
    return Milvus(
        embedding_function=bge_m3_model_online(),
        connection_args=milvus_connection_args(),
        collection_name=milvus_collection(),
        index_params={"index_type": "FLAT", "metric_type": "COSINE"},
        consistency_level="Strong",
        drop_old=False,
    )


def get_docs(user_question: str, limit: int) -> str:
    results = build_vectorstore().similarity_search_with_score(user_question, k=limit)
    docs = []
    for document, _score in results:
        docs.append(document.metadata.get("file_text", document.page_content))
    return "\n\n".join(docs)


def prepare_whole_prompt(user_question: str, limit: int) -> str:
    prompt_path = PROJECT_DIR / "prompt.txt"
    prompt = prompt_path.read_text(encoding="utf-8")
    return f"{prompt}\n\nRetrieved context:\n{get_docs(user_question, limit)}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer one RAG question from JSON.")
    parser.add_argument("--file-path", "-f", type=Path, default=PROJECT_DIR / "test.json")
    parser.add_argument("--limit", "-k", type=int, default=5)
    args = parser.parse_args()

    question, output_path = parse_json(args.file_path)
    messages = [
        SystemMessage(prepare_whole_prompt(question, args.limit)),
        HumanMessage(question),
    ]
    ai_msg = deepseek_model_online().invoke(messages)
    print(ai_msg.content)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(str(ai_msg.content), encoding="utf-8")


if __name__ == "__main__":
    main()
