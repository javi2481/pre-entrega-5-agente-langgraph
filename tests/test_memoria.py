"""Tests de la memoria del agente: AsyncSqliteSaver guarda la conversacion por thread_id
en un archivo SQLite temporal. Usan el LLM falso, sin API keys.

    python -m pytest
"""

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agent import build_graph, run_config
from tests.fakes import FakeChatModel


def contenidos(mensajes):
    return [m.content for m in mensajes]


async def test_con_el_mismo_thread_id_el_modelo_recibe_la_conversacion_anterior(tmp_path):
    model = FakeChatModel(responses=[AIMessage("El 102 tuvo 3 pedidos."), AIMessage("El último es el 1003.")])

    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "memoria.db")) as memoria:
        graph = build_graph(model, checkpointer=memoria)
        await graph.ainvoke({"messages": [HumanMessage("¿Cuántos pedidos tuvo el 102?")]}, run_config("demo"))
        await graph.ainvoke({"messages": [HumanMessage("¿Y el último?")]}, run_config("demo"))

    segunda_llamada = contenidos(model.calls[1])
    assert "¿Cuántos pedidos tuvo el 102?" in segunda_llamada
    assert "El 102 tuvo 3 pedidos." in segunda_llamada
    assert segunda_llamada[-1] == "¿Y el último?"


async def test_con_otro_thread_id_el_modelo_no_ve_la_conversacion_anterior(tmp_path):
    model = FakeChatModel(responses=[AIMessage("El 102 tuvo 3 pedidos."), AIMessage("¿El último de quién?")])

    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "memoria.db")) as memoria:
        graph = build_graph(model, checkpointer=memoria)
        await graph.ainvoke({"messages": [HumanMessage("¿Cuántos pedidos tuvo el 102?")]}, run_config("demo"))
        await graph.ainvoke({"messages": [HumanMessage("¿Y el último?")]}, run_config("otra-sesion"))

    segunda_llamada = contenidos(model.calls[1])
    assert "¿Cuántos pedidos tuvo el 102?" not in segunda_llamada
    assert segunda_llamada[-1] == "¿Y el último?"


async def test_la_memoria_sobrevive_a_cerrar_y_volver_a_abrir_la_base(tmp_path):
    """Simula reiniciar el programa: se cierra la conexion y se arma un grafo nuevo."""
    path = str(tmp_path / "memoria.db")

    async with AsyncSqliteSaver.from_conn_string(path) as memoria:
        primera = FakeChatModel(responses=[AIMessage("El 102 tuvo 3 pedidos.")])
        graph = build_graph(primera, checkpointer=memoria)
        await graph.ainvoke({"messages": [HumanMessage("¿Cuántos pedidos tuvo el 102?")]}, run_config("demo"))

    async with AsyncSqliteSaver.from_conn_string(path) as memoria:
        segunda = FakeChatModel(responses=[AIMessage("El último es el 1003.")])
        graph = build_graph(segunda, checkpointer=memoria)
        await graph.ainvoke({"messages": [HumanMessage("¿Y el último?")]}, run_config("demo"))

    assert "El 102 tuvo 3 pedidos." in contenidos(segunda.calls[0])
