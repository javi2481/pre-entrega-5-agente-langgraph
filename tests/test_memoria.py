"""Tests de la memoria del agente: AsyncSqliteSaver guarda la conversacion por thread_id
en un archivo SQLite temporal. Usan el LLM falso, sin API keys.

    python -m pytest
"""

import json
from functools import partial

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError

import agent
import main
from agent import build_graph, run_config
from tests.fakes import FakeChatModel, tool_call
from traza import guardar_traza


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


async def test_un_hilo_cortado_por_recursion_limit_se_repara_en_el_turno_siguiente(db_path, tmp_path, monkeypatch):
    """Con un limite impar el corte cae justo despues del modelo: la ultima tool call queda
    guardada sin su ToolMessage, y el proveedor rechazaria la pregunta siguiente."""
    model = FakeChatModel(
        responses=[tool_call("buscar_pedidos", f"c{i}", cliente_id=102) for i in range(2)] + [AIMessage("Hola")]
    )
    monkeypatch.setattr(agent, "RECURSION_LIMIT", 3)
    monkeypatch.setattr(main, "CHECKPOINT_DB", str(tmp_path / "memoria.db"))
    monkeypatch.setattr(main, "build_model", lambda provider: model)

    with pytest.raises(GraphRecursionError):
        await main.preguntar("pedidos del 102", "demo", None)
    respuesta = await main.preguntar("hola", "demo", None)

    assert respuesta == "Hola"
    *_, pedido, resultado, pregunta = model.calls[-1]
    assert pedido.tool_calls[0]["id"] == "c1"
    assert isinstance(resultado, ToolMessage)
    assert (resultado.tool_call_id, resultado.status) == ("c1", "error")
    assert pregunta.content == "hola"


async def test_main_guarda_la_traza_del_turno_si_se_le_pide(tmp_path, monkeypatch):
    model = FakeChatModel(responses=[AIMessage("El 102 tuvo 3 pedidos."), AIMessage("El último es el 1003.")])
    monkeypatch.setattr(main, "CHECKPOINT_DB", str(tmp_path / "memoria.db"))
    monkeypatch.setattr(main, "build_model", lambda provider: model)
    monkeypatch.setattr(main, "guardar_traza", partial(guardar_traza, carpeta=tmp_path), raising=False)

    await main.preguntar("¿Cuántos pedidos tuvo el 102?", "demo", None)
    await main.preguntar("¿Y el último?", "demo", None, nombre_traza="ejecucion2")

    traza = json.loads((tmp_path / "ejecucion2.json").read_text(encoding="utf-8"))
    assert traza["thread_id"] == "demo"
    assert traza["pregunta"] == "¿Y el último?"
    assert traza["respuesta"] == "El último es el 1003."
