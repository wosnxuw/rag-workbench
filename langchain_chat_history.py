"""Run a two-turn chat with LangChain in-memory message history."""

from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage
from langchain_core.runnables.history import RunnableWithMessageHistory

from model_providers import deepseek_model_online

store: dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


def main() -> None:
    chain = RunnableWithMessageHistory(deepseek_model_online(), get_session_history)
    config = {"configurable": {"session_id": "sample-session"}}

    first = chain.invoke([HumanMessage(content="Hi, my name is Alex.")], config=config)
    print(first.content)

    second = chain.invoke([HumanMessage(content="What is my name?")], config=config)
    print(second.content)


if __name__ == "__main__":
    main()
