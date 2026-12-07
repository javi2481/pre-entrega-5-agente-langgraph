"""Modelo de chat falso para probar el grafo sin API keys ni red.

Devuelve, en orden, las respuestas que se le pasan (AIMessage o una excepcion para
lanzar) y guarda los mensajes que recibio en cada llamada, para poder revisarlos.
"""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class FakeChatModel(BaseChatModel):
    responses: list[Any]
    calls: list[list] = []

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return ChatResult(generations=[ChatGeneration(message=response)])


def tool_call(name: str, call_id: str, **args) -> AIMessage:
    """Un AIMessage que pide ejecutar una tool, como lo devuelve un LLM real."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])
