"""Tests de las herramientas del agente y de la base de prueba.
No usan ningun LLM ni la red: las tools se invocan directo contra una base temporal.

    python -m pytest
"""

import json
import sqlite3

from seed_db import create_database
from tools import TOOLS, buscar_cliente, buscar_pedidos, detalle_pedido


async def call(tool, **args) -> str:
    """Invoca una tool igual que lo hace el ToolNode: con un dict de argumentos."""
    return await tool.ainvoke(args)


# --- La base de prueba ---


def test_create_database_carga_clientes_pedidos_e_items(tmp_path):
    path = tmp_path / "tienda.db"
    create_database(path)

    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM clientes").fetchone()[0] == 5
        assert conn.execute("SELECT COUNT(*) FROM pedidos").fetchone()[0] > 0
        assert conn.execute("SELECT COUNT(*) FROM items").fetchone()[0] > 0


def test_create_database_se_puede_correr_dos_veces_sin_duplicar(tmp_path):
    path = tmp_path / "tienda.db"
    create_database(path)
    create_database(path)

    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM clientes").fetchone()[0] == 5


# --- buscar_cliente ---


async def test_buscar_cliente_ignora_mayusculas_y_acentos(db_path):
    result = json.loads(await call(buscar_cliente, nombre="ana lopez"))

    assert result["clientes"] == [{"id": 102, "nombre": "Ana López"}]


async def test_buscar_cliente_avisa_si_hay_varias_coincidencias(db_path):
    result = json.loads(await call(buscar_cliente, nombre="García"))

    assert {c["id"] for c in result["clientes"]} == {103, 104}
    assert "aviso" in result


async def test_buscar_cliente_devuelve_error_si_no_hay_coincidencias(db_path):
    result = await call(buscar_cliente, nombre="Zuckerberg")

    assert result.startswith("Error:")


# --- buscar_pedidos ---


async def test_buscar_pedidos_del_cliente_102_coincide_con_la_consigna(db_path):
    result = json.loads(await call(buscar_pedidos, cliente_id=102))

    assert result["pedidos"] == 3
    assert result["total"] == 14500


async def test_buscar_pedidos_lista_primero_el_mas_reciente(db_path):
    result = json.loads(await call(buscar_pedidos, cliente_id=102))

    fechas = [p["fecha"] for p in result["lista"]]
    assert fechas == sorted(fechas, reverse=True)
    assert result["ultimo_pedido_id"] == result["lista"][0]["id"]


async def test_buscar_pedidos_de_cliente_sin_pedidos_da_cero(db_path):
    result = json.loads(await call(buscar_pedidos, cliente_id=105))

    assert result["pedidos"] == 0
    assert result["total"] == 0
    assert result["ultimo_pedido_id"] is None


async def test_el_total_no_suma_los_pedidos_cancelados(db_path):
    result = json.loads(await call(buscar_pedidos, cliente_id=103))

    assert result["pedidos"] == 3  # la cantidad cuenta todos, tambien el cancelado
    assert result["cancelados"] == 1
    no_cancelados = [p["total"] for p in result["lista"] if p["estado"] != "cancelado"]
    assert result["total"] == sum(no_cancelados)


async def test_el_ultimo_pedido_de_carlos_garcia_es_el_cancelado(db_path):
    result = json.loads(await call(buscar_pedidos, cliente_id=103))

    assert result["lista"][0]["estado"] == "cancelado"
    assert result["ultimo_pedido_id"] == result["lista"][0]["id"]


async def test_buscar_pedidos_de_cliente_inexistente_devuelve_error(db_path):
    result = await call(buscar_pedidos, cliente_id=999)

    assert result.startswith("Error:")


# --- detalle_pedido ---


async def test_detalle_pedido_total_es_la_suma_de_los_items(db_path):
    result = json.loads(await call(detalle_pedido, pedido_id=1003))

    suma = sum(i["cantidad"] * i["precio_unitario"] for i in result["items"])
    assert result["total"] == suma
    assert result["cliente_id"] == 102


async def test_detalle_pedido_inexistente_devuelve_error(db_path):
    result = await call(detalle_pedido, pedido_id=9999)

    assert result.startswith("Error:")


async def test_los_totales_de_buscar_pedidos_coinciden_con_detalle_pedido(db_path):
    pedidos = json.loads(await call(buscar_pedidos, cliente_id=102))

    for pedido in pedidos["lista"]:
        detalle = json.loads(await call(detalle_pedido, pedido_id=pedido["id"]))
        assert detalle["total"] == pedido["total"]


# --- Contrato con el LLM ---


def test_las_tools_tienen_nombre_descripcion_y_argumentos_documentados():
    assert [t.name for t in TOOLS] == ["buscar_cliente", "buscar_pedidos", "detalle_pedido"]
    for t in TOOLS:
        assert len(t.description) > 80, f"{t.name}: el docstring es lo que lee el LLM"
        for nombre, campo in t.args_schema.model_json_schema()["properties"].items():
            assert campo.get("description"), f"{t.name}.{nombre} no tiene descripcion"
