"""Run a small LangChain tool-calling example with a local Ollama model."""

import argparse

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama


@tool
def multiply(a: int, b: int) -> int:
    """Multiply a and b."""
    return a * b


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a model to call a multiply tool.")
    parser.add_argument("--a", type=int, default=999)
    parser.add_argument("--b", type=int, default=997)
    parser.add_argument("--model", default="llama3.1:latest")
    args = parser.parse_args()

    model = ChatOllama(model=args.model, temperature=0.2)
    model_with_tools = model.bind_tools([multiply])
    messages = [
        SystemMessage("Use tools when arithmetic is requested."),
        HumanMessage(f"Please calculate {args.a} multiplied by {args.b}."),
    ]

    response = model_with_tools.invoke(messages)
    if not response.tool_calls:
        print(response.content)
        return

    tool_call = response.tool_calls[0]
    result = multiply.invoke(tool_call["args"])
    messages.append(response)
    messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
    final_response = model.invoke(messages)
    print(final_response.content)


if __name__ == "__main__":
    main()
