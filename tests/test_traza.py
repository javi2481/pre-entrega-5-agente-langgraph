"""Tests de traza.py: convertir los mensajes de una corrida en la traza ReAct (JSON y log).
No usan LLM: los mensajes se arman a mano.

    python -m pytest
"""

import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.fakes import tool_call
from traza import armar_traza, guardar_traza, traza_a_texto

# Una corrida tipica: la pregunta, una tool y la respuesta
MENSAJES = [
    HumanMessage("¿Cuántos pedidos tuvo el cliente 102?"),
    tool_call("buscar_pedidos", "c1", cliente_id=102),
    ToolMessage('{"pedidos": 3, "total": 14500}', tool_call_id="c1", name="buscar_pedidos"),
    AIMessage("El cliente 102 tuvo 3 pedidos por $14.500."),
]


def test_armar_traza_convierte_cada_mensaje_en_un_paso():
    traza = armar_traza(MENSAJES, thread_id="demo-1", segundos=1.5)

    assert traza["thread_id"] == "demo-1"
    assert traza["pregunta"] == "¿Cuántos pedidos tuvo el cliente 102?"
    assert [p["tipo"] for p in traza["pasos"]] == ["accion", "observacion", "respuesta"]
    assert traza["pasos"][0] == {"tipo": "accion", "tool": "buscar_pedidos", "args": {"cliente_id": 102}}
    assert traza["pasos"][1]["resultado"] == '{"pedidos": 3, "total": 14500}'
    assert traza["respuesta"] == "El cliente 102 tuvo 3 pedidos por $14.500."
    assert traza["tool_calls"] == 1
    assert traza["segundos"] == 1.5


def test_armar_traza_toma_solo_el_ultimo_turno_de_una_conversacion_con_memoria():
    """Con memoria, el resultado trae toda la conversacion; la traza es solo la ultima pregunta."""
    segundo_turno = [HumanMessage("¿Y el último?"), AIMessage("Es el pedido 1003.")]

    traza = armar_traza(MENSAJES + segundo_turno, thread_id="demo-1", segundos=0.8)

    assert traza["pregunta"] == "¿Y el último?"
    assert traza["tool_calls"] == 0
    assert [p["tipo"] for p in traza["pasos"]] == ["respuesta"]


def test_armar_traza_suma_los_tokens_de_las_llamadas_al_modelo():
    accion = tool_call("buscar_pedidos", "c1", cliente_id=102)
    accion.usage_metadata = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}
    respuesta = AIMessage("ok", usage_metadata={"input_tokens": 150, "output_tokens": 10, "total_tokens": 160})
    mensajes = [MENSAJES[0], accion, MENSAJES[2], respuesta]

    traza = armar_traza(mensajes, thread_id="t", segundos=1)

    assert traza["tokens"] == {"entrada": 250, "salida": 30}


def test_traza_a_texto_sigue_el_formato_de_la_consigna():
    texto = traza_a_texto(armar_traza(MENSAJES, thread_id="demo-1", segundos=1.5))

    assert 'Usuario: "¿Cuántos pedidos tuvo el cliente 102?"' in texto
    assert "→ El agente decide usar la herramienta: buscar_pedidos(cliente_id=102)" in texto
    assert '→ La herramienta devuelve: {"pedidos": 3, "total": 14500}' in texto
    assert 'Respuesta: "El cliente 102 tuvo 3 pedidos por $14.500."' in texto


def test_guardar_traza_escribe_json_y_log(tmp_path):
    traza = armar_traza(MENSAJES, thread_id="demo-1", segundos=1.5)

    guardar_traza(traza, "multipaso", carpeta=tmp_path)

    assert json.loads((tmp_path / "multipaso.json").read_text(encoding="utf-8")) == traza
    assert "→ El agente decide usar" in (tmp_path / "multipaso.log").read_text(encoding="utf-8")
