"""Corre los escenarios de la consigna contra el LLM real y guarda sus trazas en traces/.

Lee:  .env (proveedor y API key) y data/tienda.db
Deja: traces/<escenario>.json y traces/<escenario>.log, una por cada pregunta

    python run_demo.py

Cada escenario es una conversacion (un thread_id) con una o varias preguntas.
La memoria de la demo es una base SQLite en memoria: arranca vacia en cada corrida,
asi las trazas siempre muestran lo mismo. (main.py usa un archivo, para que persista.)
"""

import asyncio
import sys
import time

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agent import build_graph, run_config
from llm import build_model
from traza import armar_traza, guardar_traza, traza_a_texto

# nombre del escenario -> preguntas de la conversacion, en orden
ESCENARIOS = {
    # Autonomia: no necesita herramientas, el agente responde directo
    "01_sin_herramientas": ["¿Qué tipo de consultas podés responder?"],
    # Razonamiento multi-paso: buscar_cliente -> buscar_pedidos -> detalle_pedido
    "02_multipaso": ["¿Cuánto gastó Ana López en total y qué compró en su último pedido?"],
    # Ciclo de retorno: el id no existe, la tool devuelve "Error:" y el agente prueba por nombre
    "03_error_y_reintento": ["Pasame los pedidos del cliente 999, creo que se llama Juan Pérez."],
    # Ambiguedad + memoria: hay dos García, pide aclaracion y despues recuerda de quien hablamos
    "04_ambiguedad_y_memoria": [
        "¿Cuál fue el último pedido de García?",
        "Carlos",
        "¿Y el anterior?",
    ],
    # El ejemplo de la consigna, con la pregunta de seguimiento en el mismo thread
    "05_ejemplo_consigna": [
        "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?",
        "¿Y el último?",
    ],
}


async def correr_escenarios() -> None:
    model = build_model()
    async with AsyncSqliteSaver.from_conn_string(":memory:") as memoria:
        graph = build_graph(model, checkpointer=memoria)

        for escenario, preguntas in ESCENARIOS.items():
            for numero, pregunta in enumerate(preguntas, start=1):
                inicio = time.perf_counter()
                result = await graph.ainvoke({"messages": [HumanMessage(pregunta)]}, run_config(escenario))
                segundos = round(time.perf_counter() - inicio, 2)

                traza = armar_traza(result["messages"], thread_id=escenario, segundos=segundos)
                nombre = escenario if len(preguntas) == 1 else f"{escenario}_turno{numero}"
                guardar_traza(traza, nombre)
                print(traza_a_texto(traza))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv()
    asyncio.run(correr_escenarios())
