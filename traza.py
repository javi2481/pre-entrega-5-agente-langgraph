"""Convierte los mensajes de una corrida del agente en la traza ReAct de la consigna.

La traza muestra cada paso: que tool decidio usar el agente (accion), que le devolvio
(observacion) y la respuesta final. Se guarda en traces/ como .json y como .log.
Lo usa run_demo.py.
"""

import json
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

CARPETA_TRAZAS = Path(__file__).parent / "traces"


def armar_traza(mensajes: list[BaseMessage], thread_id: str, segundos: float) -> dict:
    """Arma la traza del ultimo turno: desde la ultima pregunta del usuario hasta el final.
    Con memoria, `mensajes` trae toda la conversacion, pero la traza es solo de la ultima pregunta."""
    ultima_pregunta = 0
    for i, mensaje in enumerate(mensajes):
        if isinstance(mensaje, HumanMessage):
            ultima_pregunta = i
    turno = mensajes[ultima_pregunta + 1 :]

    pasos = []
    tokens = {"entrada": 0, "salida": 0}
    for mensaje in turno:
        if isinstance(mensaje, AIMessage):
            if mensaje.usage_metadata:
                tokens["entrada"] += mensaje.usage_metadata["input_tokens"]
                tokens["salida"] += mensaje.usage_metadata["output_tokens"]
            for llamada in mensaje.tool_calls:
                pasos.append({"tipo": "accion", "tool": llamada["name"], "args": llamada["args"]})
            if not mensaje.tool_calls:
                pasos.append({"tipo": "respuesta", "texto": mensaje.content})
        elif isinstance(mensaje, ToolMessage):
            pasos.append({"tipo": "observacion", "tool": mensaje.name, "resultado": mensaje.content})

    return {
        "thread_id": thread_id,
        "pregunta": mensajes[ultima_pregunta].content,
        "pasos": pasos,
        "respuesta": turno[-1].content,
        "tool_calls": sum(1 for p in pasos if p["tipo"] == "accion"),
        "tokens": tokens,
        "segundos": segundos,
    }


def traza_a_texto(traza: dict) -> str:
    """La traza en el formato del ejemplo de la consigna."""
    lineas = [f"[thread_id: {traza['thread_id']}]", f'Usuario: "{traza["pregunta"]}"']
    for paso in traza["pasos"]:
        if paso["tipo"] == "accion":
            args = ", ".join(f"{nombre}={valor!r}" for nombre, valor in paso["args"].items())
            lineas.append(f"→ El agente decide usar la herramienta: {paso['tool']}({args})")
        elif paso["tipo"] == "observacion":
            lineas.append(f"→ La herramienta devuelve: {paso['resultado']}")
    lineas.append(f'Respuesta: "{traza["respuesta"]}"')
    lineas.append(
        f"({traza['tool_calls']} llamadas a herramientas · "
        f"{traza['tokens']['entrada']} tokens de entrada, {traza['tokens']['salida']} de salida · "
        f"{traza['segundos']} s)"
    )
    return "\n".join(lineas) + "\n"


def guardar_traza(traza: dict, nombre: str, carpeta: Path = CARPETA_TRAZAS) -> None:
    """Guarda la traza como <nombre>.json y <nombre>.log."""
    carpeta = Path(carpeta)
    carpeta.mkdir(exist_ok=True)
    (carpeta / f"{nombre}.json").write_text(json.dumps(traza, ensure_ascii=False, indent=2), encoding="utf-8")
    (carpeta / f"{nombre}.log").write_text(traza_a_texto(traza), encoding="utf-8")
