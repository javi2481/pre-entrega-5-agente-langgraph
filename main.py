"""Hace una pregunta al agente desde la consola, con memoria por thread_id.

Lee:  .env (proveedor y API key) y data/tienda.db
Deja: la conversacion guardada en checkpoints.db (AsyncSqliteSaver) y, con --traza, la
      traza de la pregunta en traces/<nombre>.json y traces/<nombre>.log

    python main.py "¿Cuántos pedidos tuvo el cliente 102?" --thread demo-1
    python main.py "¿Y el último?" --thread demo-1          <- recuerda lo anterior
    python main.py "Hola" --provider anthropic
    python main.py "Hola" --traza prueba                    <- guarda traces/prueba.json y .log

Con el mismo --thread, el agente recuerda la conversacion aunque se cierre el programa.
"""

import argparse
import asyncio
import sys
import time

import anthropic
import openai
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError

from agent import RECURSION_LIMIT, build_graph, reparar_hilo, run_config
from llm import PROVIDERS, build_model
from traza import armar_traza, guardar_traza

CHECKPOINT_DB = "checkpoints.db"


async def preguntar(
    pregunta: str, thread_id: str, provider: str | None, nombre_traza: str | None = None
) -> str:
    model = build_model(provider)
    async with AsyncSqliteSaver.from_conn_string(CHECKPOINT_DB) as memoria:
        graph = build_graph(model, checkpointer=memoria)
        config = run_config(thread_id)
        await reparar_hilo(graph, config)
        inicio = time.perf_counter()
        result = await graph.ainvoke({"messages": [HumanMessage(pregunta)]}, config)
        segundos = round(time.perf_counter() - inicio, 2)
    if nombre_traza:
        guardar_traza(armar_traza(result["messages"], thread_id, segundos), nombre_traza)
    return result["messages"][-1].content


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # sin esto, la consola de Windows rompe los acentos
    load_dotenv()

    parser = argparse.ArgumentParser(description="Pregunta al agente de la tienda.")
    parser.add_argument("pregunta")
    parser.add_argument("--thread", default="demo", help="id de la conversacion (default: demo)")
    parser.add_argument("--provider", choices=PROVIDERS, help="pisa LLM_PROVIDER del .env")
    parser.add_argument("--traza", metavar="NOMBRE", help="guarda la traza en traces/NOMBRE.json y .log")
    args = parser.parse_args()

    try:
        respuesta = asyncio.run(preguntar(args.pregunta, args.thread, args.provider, args.traza))
    except ValueError as e:  # falta una variable del .env o el proveedor no existe
        print(f"[error de configuracion] {e}")
        sys.exit(1)
    except GraphRecursionError:
        print(f"[error] el agente supero el limite de {RECURSION_LIMIT} pasos sin responder.")
        sys.exit(1)
    except (openai.APIError, anthropic.APIError) as e:
        print(f"[error del proveedor] {type(e).__name__}: {e}")
        sys.exit(1)

    print(respuesta)


if __name__ == "__main__":
    main()
