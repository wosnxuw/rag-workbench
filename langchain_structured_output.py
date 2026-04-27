"""Extract structured API information from a text file with LangChain."""

import argparse
import json
from pathlib import Path
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field


class ParameterInfo(BaseModel):
    name: str = Field(..., description="Parameter name")
    description: str = Field(..., description="Parameter meaning")


class ApiInterface(BaseModel):
    name: str = Field(..., description="Interface or function name")
    signature: str = Field(..., description="Complete function signature")
    description: str = Field(..., description="What the interface does")
    parameters: list[ParameterInfo] = Field(default_factory=list)
    sample_code: Optional[str] = Field(default=None, description="Optional sample code")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract structured API metadata.")
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--model", default="llama3.1:latest")
    args = parser.parse_args()

    document = args.input_file.expanduser().read_text(encoding="utf-8")
    model = ChatOllama(model=args.model, temperature=0.2)
    structured_model = model.with_structured_output(ApiInterface)
    result = structured_model.invoke(
        [
            SystemMessage("Extract one API interface from the user-provided text."),
            HumanMessage(document),
        ]
    )
    print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
