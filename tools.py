"""Herramientas del agente: consultas de solo lectura a la base de la tienda.

Lee:  data/tienda.db (si no existe, la crea con seed_db.py)
Deja: nada; cada tool devuelve un texto que el LLM lee como observacion
Las usa agent.py a traves del ToolNode.

Reglas que siguen las tres tools:
- El docstring es lo unico que el LLM ve para decidir cuando usarlas: por eso es largo y concreto.
- Devuelven JSON cuando encuentran datos y un texto que empieza con "Error:" cuando no.
  No lanzan excepciones: asi el agente lee el error y decide si reintenta o pide aclaracion.
- Son async y consultan SQLite con asyncio.to_thread, para no bloquear el event loop.
"""

import asyncio
import json
import sqlite3
from contextlib import closing
import unicodedata

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from seed_db import DB_PATH, create_database


def _connect() -> sqlite3.Connection:
    if not DB_PATH.exists():
        create_database(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _normalize(text: str) -> str:
    """Minusculas y sin acentos: "Ana López" -> "ana lopez"."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower().strip()


def _to_json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False)


# --- Consultas (sincronas, se corren en un hilo aparte) ---

_PEDIDOS_CON_TOTAL = """
    SELECT p.id, p.fecha, p.estado, SUM(i.cantidad * i.precio_unitario) AS total
    FROM pedidos p JOIN items i ON i.pedido_id = p.id
    WHERE p.cliente_id = ?
    GROUP BY p.id
    ORDER BY p.fecha DESC
"""


def _buscar_cliente(nombre: str) -> str:
    buscado = _normalize(nombre)
    with closing(_connect()) as conn:
        rows = conn.execute("SELECT id, nombre FROM clientes ORDER BY id").fetchall()

    clientes = [{"id": r["id"], "nombre": r["nombre"]} for r in rows if buscado in _normalize(r["nombre"])]

    if not clientes:
        return f"Error: no hay clientes cuyo nombre contenga '{nombre}'. Pedile al usuario el nombre completo o el id."

    result = {"clientes": clientes}
    if len(clientes) > 1:
        result["aviso"] = f"Hay {len(clientes)} clientes que coinciden. Pedile al usuario que aclare cual antes de seguir."
    return _to_json(result)


def _buscar_pedidos(cliente_id: int) -> str:
    with closing(_connect()) as conn:
        cliente = conn.execute("SELECT nombre FROM clientes WHERE id = ?", (cliente_id,)).fetchone()
        if cliente is None:
            return f"Error: el cliente {cliente_id} no existe. Si tenes el nombre, buscalo con buscar_cliente."
        rows = conn.execute(_PEDIDOS_CON_TOTAL, (cliente_id,)).fetchall()

    lista = [dict(r) for r in rows]
    return _to_json(
        {
            "cliente_id": cliente_id,
            "cliente": cliente["nombre"],
            "pedidos": len(lista),
            "total": sum(p["total"] for p in lista),
            "ultimo_pedido_id": lista[0]["id"] if lista else None,
            "lista": lista,
        }
    )


def _detalle_pedido(pedido_id: int) -> str:
    with closing(_connect()) as conn:
        pedido = conn.execute(
            "SELECT id, cliente_id, fecha, estado FROM pedidos WHERE id = ?", (pedido_id,)
        ).fetchone()
        if pedido is None:
            return f"Error: el pedido {pedido_id} no existe. Usa buscar_pedidos para ver los ids validos del cliente."
        items = conn.execute(
            "SELECT producto, cantidad, precio_unitario FROM items WHERE pedido_id = ?", (pedido_id,)
        ).fetchall()

    items = [dict(i) for i in items]
    return _to_json(
        {
            **dict(pedido),
            "items": items,
            "total": sum(i["cantidad"] * i["precio_unitario"] for i in items),
        }
    )


# --- Tools que ve el LLM ---


class BuscarClienteInput(BaseModel):
    nombre: str = Field(description="Nombre o parte del nombre del cliente, por ejemplo 'Ana López' o 'García'.")


class BuscarPedidosInput(BaseModel):
    cliente_id: int = Field(description="Id numerico del cliente, por ejemplo 102. Si no lo sabes, usa buscar_cliente.")


class DetallePedidoInput(BaseModel):
    pedido_id: int = Field(description="Id numerico del pedido, por ejemplo 1003. Sale de buscar_pedidos.")


@tool(args_schema=BuscarClienteInput)
async def buscar_cliente(nombre: str) -> str:
    """Busca clientes de la tienda por nombre y devuelve su id.

    Usala cuando el usuario nombra a un cliente pero no da su id: las otras herramientas
    necesitan el id. No distingue mayusculas ni acentos. Si devuelve varios clientes con
    un "aviso", no elijas uno al azar: pedile al usuario que aclare a cual se refiere.
    """
    return await asyncio.to_thread(_buscar_cliente, nombre)


@tool(args_schema=BuscarPedidosInput)
async def buscar_pedidos(cliente_id: int) -> str:
    """Devuelve el resumen de pedidos de un cliente: cantidad, total gastado en pesos y la
    lista de pedidos (id, fecha, estado y total), del mas reciente al mas antiguo.

    Usala para preguntas sobre cuantos pedidos hizo un cliente, cuanto gasto en total o
    cual fue su ultimo pedido (campo "ultimo_pedido_id"). No incluye los productos: para
    eso usa detalle_pedido con el id del pedido.
    """
    return await asyncio.to_thread(_buscar_pedidos, cliente_id)


@tool(args_schema=DetallePedidoInput)
async def detalle_pedido(pedido_id: int) -> str:
    """Devuelve el detalle de un pedido: fecha, estado, cliente, productos comprados con
    cantidad y precio unitario, y el total en pesos.

    Usala cuando el usuario pregunta que compro en un pedido, que productos tenia o en que
    estado esta. Necesita el id del pedido, que se obtiene con buscar_pedidos.
    """
    return await asyncio.to_thread(_detalle_pedido, pedido_id)


TOOLS = [buscar_cliente, buscar_pedidos, detalle_pedido]
