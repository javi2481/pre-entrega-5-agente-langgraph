"""Tests del grafo ReAct con un LLM falso: ruteo a las tools, ciclo de vuelta al
modelo, manejo de errores y limites. Las tools corren de verdad contra una base temporal.

    python -m pytest
"""

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from agent import RECURSION_LIMIT, build_graph, run_config
from tests.fakes import FakeChatModel, tool_call

REQUEST = httpx.Request("POST", "https://api.test/v1/chat/completions")


async def ask(graph, question: str) -> list:
    result = await graph.ainvoke({"messages": [HumanMessage(question)]}, run_config())
    return result["messages"]


def tool_messages(messages: list) -> list[ToolMessage]:
    return [m for m in messages if isinstance(m, ToolMessage)]


# --- Estructura ---


def test_el_grafo_tiene_nodo_agent_y_nodo_tools():
    graph = build_graph(FakeChatModel(responses=[]))

    assert {"agent", "tools"} <= set(graph.get_graph().nodes)


def test_run_config_define_recursion_limit_y_thread_id():
    config = run_config("demo-1")

    assert config["recursion_limit"] == RECURSION_LIMIT == 10
    assert config["configurable"]["thread_id"] == "demo-1"


# --- Autonomia: el modelo decide si usa tools ---


async def test_sin_tool_calls_responde_directo_sin_pasar_por_tools(db_path):
    model = FakeChatModel(responses=[AIMessage("Puedo consultar clientes y pedidos.")])

    messages = await ask(build_graph(model), "¿Qué podés hacer?")

    assert tool_messages(messages) == []
    assert messages[-1].content == "Puedo consultar clientes y pedidos."


async def test_multipaso_encadena_dos_tools_y_vuelve_al_modelo(db_path):
    model = FakeChatModel(
        responses=[
            tool_call("buscar_cliente", "c1", nombre="Ana López"),
            tool_call("buscar_pedidos", "c2", cliente_id=102),
            AIMessage("Ana López tuvo 3 pedidos por $14.500."),
        ]
    )

    messages = await ask(build_graph(model), "¿Cuánto gastó Ana López?")

    observaciones = tool_messages(messages)
    assert [m.name for m in observaciones] == ["buscar_cliente", "buscar_pedidos"]
    assert '"total": 14500' in observaciones[1].content
    assert len(model.calls) == 3  # el ciclo volvio al modelo despues de cada tool
    assert messages[-1].content == "Ana López tuvo 3 pedidos por $14.500."


async def test_cada_llamada_al_modelo_empieza_con_el_system_prompt(db_path):
    model = FakeChatModel(responses=[tool_call("buscar_pedidos", "c1", cliente_id=102), AIMessage("ok")])

    await ask(build_graph(model), "pedidos del 102")

    for received in model.calls:
        assert isinstance(received[0], SystemMessage)


# --- Ciclo de retorno: el error de una tool vuelve al modelo ---


async def test_el_error_de_una_tool_llega_al_modelo_para_que_reintente(db_path):
    model = FakeChatModel(
        responses=[
            tool_call("buscar_pedidos", "c1", cliente_id=999),
            tool_call("buscar_cliente", "c2", nombre="Ana"),
            AIMessage("Encontré a Ana López (102)."),
        ]
    )

    messages = await ask(build_graph(model), "pedidos del cliente 999, Ana")

    segunda_llamada = model.calls[1]
    assert segunda_llamada[-1].content.startswith("Error:")
    assert messages[-1].content == "Encontré a Ana López (102)."


async def test_argumentos_invalidos_no_rompen_el_grafo(db_path):
    """Si el LLM manda un id que no es numero, el ToolNode devuelve el error como
    ToolMessage en vez de lanzar la excepcion."""
    model = FakeChatModel(
        responses=[tool_call("buscar_pedidos", "c1", cliente_id="no-es-un-numero"), AIMessage("¿Cuál es el id?")]
    )

    messages = await ask(build_graph(model), "pedidos de no-es-un-numero")

    assert tool_messages(messages)[0].status == "error"
    assert messages[-1].content == "¿Cuál es el id?"


# --- Limites y errores del proveedor ---


async def test_recursion_limit_corta_un_bucle_infinito_de_tools(db_path):
    model = FakeChatModel(responses=[tool_call("buscar_pedidos", f"c{i}", cliente_id=102) for i in range(50)])

    with pytest.raises(GraphRecursionError):
        await ask(build_graph(model), "pedidos del 102")


async def test_un_error_transitorio_se_reintenta():
    model = FakeChatModel(responses=[openai.APIConnectionError(request=REQUEST), AIMessage("Hola")])

    messages = await ask(build_graph(model, retry_backoff=False), "hola")

    assert len(model.calls) == 2
    assert messages[-1].content == "Hola"


async def test_un_error_permanente_no_se_reintenta():
    error = openai.AuthenticationError("key invalida", response=httpx.Response(401, request=REQUEST), body=None)
    model = FakeChatModel(responses=[error, AIMessage("no deberia llegar")])

    with pytest.raises(openai.AuthenticationError):
        await ask(build_graph(model, retry_backoff=False), "hola")
    assert len(model.calls) == 1


# --- Estado sucio: el historial se recorta antes de llamar al modelo ---


async def test_un_historial_largo_se_recorta_empezando_por_un_mensaje_del_usuario():
    historial = []
    for i in range(30):
        historial += [HumanMessage(f"pregunta {i} " + "x" * 200), AIMessage(f"respuesta {i} " + "y" * 200)]
    model = FakeChatModel(responses=[AIMessage("ok")])
    graph = build_graph(model, max_context_tokens=500)

    await graph.ainvoke({"messages": [*historial, HumanMessage("última")]}, run_config())

    recibido = model.calls[0]
    assert isinstance(recibido[0], SystemMessage)
    assert isinstance(recibido[1], HumanMessage)
    assert len(recibido) < len(historial)
    assert recibido[-1].content == "última"
