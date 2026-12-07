# Agente de razonamiento cíclico con memoria persistente

**Un agente ReAct con LangGraph que responde preguntas sobre los clientes y pedidos de una tienda: decide solo qué herramienta usar, mira el resultado, vuelve a decidir, y recuerda la conversación aunque se cierre el programa.**

En las pre-entregas anteriores armamos [un cliente async de LLMs](https://github.com/javi2481/unified-async-llm-client), [una cadena LCEL validada](https://github.com/javi2481/technical-entity-pipeline) y [un RAG en Pinecone](https://github.com/javi2481/pre-entrega-4-rag-pinecone). Todos eran flujos en línea recta. Acá el flujo es un **ciclo**: el modelo pide una herramienta, ve lo que devuelve y decide si pide otra o si ya puede responder. La conversación se guarda en SQLite con un **checkpointer**, así que con el mismo `thread_id` el agente se acuerda de lo que se habló.

**La consigna, en una línea:** un `StateGraph` que herede de `MessagesState`, con nodo de modelo, nodo de herramientas y `tools_condition`; al menos una herramienta propia con `@tool`; persistencia con `SqliteSaver` por `thread_id`; una prueba donde la herramienta se use 2 o más veces con `recursion_limit` definido; y la traza ReAct en JSON o log.

| | |
|---|---|
| **Tipo** | Pre-entrega 5 |
| **Autor** | Rodolfo Javier Berrone |
| **Año** | 2026 |
| **Datos** | Base SQLite simulada: 5 clientes, 8 pedidos, 13 productos vendidos |
| **Resultado** | 5 escenarios reales, 8 preguntas, 11 llamadas a herramientas · 43 tests sin API keys |

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C)
![SQLite](https://img.shields.io/badge/memoria-AsyncSqliteSaver-003B57?logo=sqlite&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-OpenAI%20%7C%20Anthropic-412991)

## Contenido

- [El proyecto en una imagen](#el-proyecto-en-una-imagen)
- [Cómo funciona](#cómo-funciona)
- [Evidencias por criterio de la consigna](#evidencias-por-criterio-de-la-consigna)
- [1. Las herramientas](#1-las-herramientas)
- [2. El estado y el grafo](#2-el-estado-y-el-grafo)
- [3. La memoria](#3-la-memoria)
- [4. Las trazas](#4-las-trazas)
- [Manejo de errores](#manejo-de-errores)
- [Qué aprendimos](#qué-aprendimos)
- [Costos](#costos)
- [Reproducir](#reproducir)
- [Variables de entorno](#variables-de-entorno)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Convenciones del proyecto](#convenciones-del-proyecto)
- [Glosario rápido](#glosario-rápido)
- [Créditos](#créditos)

## El proyecto en una imagen

Una conversación real (escenario 4), con la memoria en juego en cada turno. Las respuestas son textuales (los `**` son el Markdown que devolvió el modelo); los JSON de las herramientas están abreviados con `...`:

```text
Usuario: "¿Cuál fue el último pedido de García?"
→ El agente decide usar la herramienta: buscar_cliente(nombre='García')
→ La herramienta devuelve: {"clientes": [{"id": 103, "nombre": "Carlos García"}, {"id": 104, "nombre": "Marta García"}], "aviso": "Hay 2 clientes que coinciden..."}
Respuesta: "Hay dos clientes con el apellido García: Carlos García y Marta García. ¿A cuál te refieres?"

Usuario: "Carlos"
→ El agente decide usar la herramienta: buscar_pedidos(cliente_id=103)
→ La herramienta devuelve: {..., "pedidos": 3, "cancelados": 1, "ultimo_pedido_id": 1008, ...}
Respuesta: "El último pedido de Carlos García fue el **pedido ID 1008**, realizado el **25 de noviembre de 2026**, pero está **cancelado** y tuvo un total de **$15.000**."

Usuario: "¿Y el anterior?"
→ El agente decide usar la herramienta: detalle_pedido(pedido_id=1004)
→ La herramienta devuelve: {"id": 1004, ..., "items": [{"producto": "Monitor 24 pulgadas", ...}], "total": 95000}
Respuesta: "El pedido anterior (ID **1004**) de Carlos García fue realizado el **12 de octubre de 2026**, estaba **entregado** y consistió en **1 Monitor de 24 pulgadas** con un total de **$95.000**."
```

"Carlos" solo tiene sentido si el agente recuerda que estábamos hablando de los García, y "¿Y el anterior?" solo tiene sentido si recuerda la lista de pedidos de Carlos. Ninguna de las dos preguntas repite el contexto: lo pone la memoria.

## Cómo funciona

```mermaid
flowchart TD
    subgraph S1["1. Entrada"]
        U(["Pregunta del usuario<br/>+ thread_id"])
    end

    subgraph S2["2. Grafo ReAct (LangGraph)"]
        A["agent<br/>LLM con bind_tools()<br/>decide: ¿tool o respuesta?"]
        C{"tools_condition<br/>¿pidió tools?"}
        T["tools<br/>ToolNode: ejecuta la tool<br/>y devuelve la observación"]
    end

    subgraph S3["3. Datos y memoria"]
        DB[("data/tienda.db<br/>clientes · pedidos · items")]
        M[("checkpoints.db<br/>AsyncSqliteSaver<br/>un historial por thread_id")]
    end

    subgraph S4["4. Salida"]
        R[/"Respuesta"/]
        TR[/"traces/*.json y *.log"/]
    end

    U --> A
    A --> C
    C -->|"sí"| T
    T -->|"vuelve al modelo:<br/>este es el ciclo"| A
    C -->|"no"| R
    T <-.-> DB
    A <-.->|"guarda y recupera<br/>el estado"| M
    R -.-> TR

    classDef entrada fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef grafo fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef datos fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef salida fill:#fce7f3,stroke:#db2777,color:#831843

    class U entrada
    class A,C,T grafo
    class DB,M datos
    class R,TR salida

    style S1 fill:#eff6ff,stroke:#2563eb,color:#1e3a8a
    style S2 fill:#fffbeb,stroke:#d97706,color:#78350f
    style S3 fill:#f0fdf4,stroke:#16a34a,color:#14532d
    style S4 fill:#fdf2f8,stroke:#db2777,color:#831843
```

| Etapa | Pregunta que responde | Dónde |
|---|---|---|
| **1. Entrada** (azul) | ¿Qué se pregunta y en qué conversación? | `main.py` o `run_demo.py` |
| **2. Grafo** (amarillo) | ¿Qué hace el agente con la pregunta? | `agent.py` |
| **3. Datos y memoria** (verde) | ¿De dónde salen los datos y dónde se guarda la conversación? | `tools.py`, `seed_db.py`, `AsyncSqliteSaver` |
| **4. Salida** (rosa) | ¿Qué respondió y cómo llegó ahí? | la respuesta y `traza.py` |

## Evidencias por criterio de la consigna

Cada requisito, dónde está en el código y cómo verificarlo. Las salidas son de corridas reales (07/12/2026) con OpenAI.

| # | Requisito | Dónde | Cómo verificarlo | Evidencia |
|---|---|---|---|---|
| 1 | `StateGraph` que hereda de `MessagesState` | `AgentState` y `build_graph()` en [agent.py](agent.py) | `python -m pytest tests/test_agent.py` | [A](#a-tests) |
| 2 | Nodo de modelo + nodo de herramientas + `tools_condition` | `build_graph()` en [agent.py](agent.py) | test `test_el_grafo_tiene_nodo_agent_y_nodo_tools` | [A](#a-tests) |
| 3 | LLM vinculado a las herramientas (`bind_tools`) | `build_graph()` en [agent.py](agent.py), modelo de [llm.py](llm.py) | `python main.py "pregunta"` | [C](#c-trazas) |
| 4 | Al menos 1 herramienta con `@tool` y docstring descriptivo | 3 tools en [tools.py](tools.py) | test `test_las_tools_tienen_nombre_descripcion_y_argumentos_documentados` | [A](#a-tests) |
| 5 | **Autonomía:** el agente decide cuándo usar una tool, sin `if/else` | el ruteo lo hace `tools_condition` según lo que pide el modelo | [traces/01_sin_herramientas.log](traces/01_sin_herramientas.log): 0 tools | [C](#c-trazas) |
| 6 | **Multi-paso:** la herramienta se invoca 2 o más veces | escenarios de [run_demo.py](run_demo.py) | [traces/02_multipaso.log](traces/02_multipaso.log): 3 tools encadenadas | [C](#c-trazas) |
| 7 | **Ciclo de retorno:** ante un error o información incompleta, reintenta o pide aclaración | las tools devuelven `Error:` o un `aviso`; el system prompt indica qué hacer | [traces/03_error_y_reintento.log](traces/03_error_y_reintento.log) y [04 turno 1](traces/04_ambiguedad_y_memoria_turno1.log) | [C](#c-trazas) |
| 8 | `recursion_limit` definido | `RECURSION_LIMIT = 10` en `run_config()` de [agent.py](agent.py) | test `test_recursion_limit_corta_un_bucle_infinito_de_tools` | [A](#a-tests) |
| 9 | **Persistencia con `SqliteSaver` + `thread_id`** | `AsyncSqliteSaver` en [main.py](main.py) | dos corridas de `main.py` con el mismo `--thread` | [B](#b-memoria-entre-procesos) |
| 10 | Traza de ejecución en `.json` o log | [traza.py](traza.py), [traces/](traces/) | `python run_demo.py` | [C](#c-trazas) |
| 11 | **Estado sucio:** no mandar un contexto infinito | `trim_messages` en `call_model()` de [agent.py](agent.py) | test `test_un_historial_largo_se_recorta_empezando_por_un_mensaje_del_usuario` | [A](#a-tests) |
| 12 | Código limpio: Python 3.12, type hints, asyncio | todo el repo; el grafo se invoca con `ainvoke` | `python --version` | — |
| 13 | Sin API keys en el repo | [.env.example](.env.example), `.env` en [.gitignore](.gitignore) | `git ls-files` | — |

### A. Tests

43 tests, sin `.env` ni conexión: el LLM se reemplaza por un modelo falso con respuestas guionadas ([tests/fakes.py](tests/fakes.py)) y la base SQLite se crea en una carpeta temporal. Corren también en [GitHub Actions](.github/workflows/tests.yml).

```text
$ python -m pytest -q
...........................................                              [100%]
43 passed in 5.86s
```

| Archivo | Tests | Qué prueba |
|---|---:|---|
| `tests/test_tools.py` | 15 | la base de prueba, búsqueda sin acentos, ambigüedad, errores, que el total no sume cancelados, y que cada tool tenga docstring y argumentos documentados |
| `tests/test_agent.py` | 11 | estructura del grafo, respuesta directa sin tools, multi-paso, que el error de una tool vuelva al modelo, `recursion_limit`, reintento de errores transitorios y recorte del historial |
| `tests/test_llm.py` | 9 | elección de proveedor desde el `.env`, errores de configuración, timeout, `max_retries=0`, qué errores se reintentan |
| `tests/test_memoria.py` | 3 | mismo `thread_id` recuerda, otro `thread_id` no, y la memoria sobrevive a cerrar y abrir la base |
| `tests/test_traza.py` | 5 | armado de la traza, solo el último turno, suma de tokens, formato del log y guardado |

### B. Memoria entre procesos

Cada línea es un proceso nuevo de Python: el agente no tiene nada en memoria RAM, todo sale de `checkpoints.db`.

```text
$ python main.py "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?" --thread demo-1
El cliente 102, Ana López, tuvo un total de 3 pedidos y gastó $14.500.

$ python main.py "¿y el último?" --thread demo-1
El último pedido, realizado el 20 de noviembre de 2026, tiene el estado "en camino" y su total es $7.000. Incluye:
- 1 Teclado mecánico a $5.500
- 1 Soporte para notebook a $1.500

$ python main.py "¿y el último?" --thread otra-sesion
Necesito saber a qué cliente te refieres para poder encontrar su último pedido. ¿Puedes darme el nombre del cliente?
```

Con el mismo `thread_id` sabe de quién hablamos; con otro, no mezcla las conversaciones.

### C. Trazas

`python run_demo.py` corre 5 escenarios contra el LLM real y guarda cada pregunta como `.json` y `.log` en [traces/](traces/):

| Escenario | Qué demuestra | Tools | Tokens (entrada / salida) |
|---|---|---:|---:|
| [01 Sin herramientas](traces/01_sin_herramientas.log) | Autonomía: responde directo | 0 | 529 / 70 |
| [02 Multi-paso](traces/02_multipaso.log) | `buscar_cliente` → `buscar_pedidos` → `detalle_pedido` | 3 | 2734 / 116 |
| [03 Error y reintento](traces/03_error_y_reintento.log) | El id 999 no existe: lee el `Error:` y busca por nombre | 3 | 2483 / 109 |
| [04 Ambigüedad y memoria](traces/04_ambiguedad_y_memoria_turno1.log) (3 turnos) | Pide aclaración entre dos García y sigue la conversación | 3 | 4413 / 171 |
| [05 Ejemplo de la consigna](traces/05_ejemplo_consigna_turno1.log) (2 turnos) | 3 pedidos, $14.500, y "¿Y el último?" | 2 | 2856 / 129 |

El escenario 3 es el ciclo de retorno de la consigna (copia textual de [traces/03_error_y_reintento.log](traces/03_error_y_reintento.log), con el último JSON abreviado):

```text
Usuario: "Pasame los pedidos del cliente 999, creo que se llama Juan Pérez."
→ El agente decide usar la herramienta: buscar_pedidos(cliente_id=999)
→ La herramienta devuelve: Error: el cliente 999 no existe. Si tenes el nombre, buscalo con buscar_cliente.
→ El agente decide usar la herramienta: buscar_cliente(nombre='Juan Pérez')
→ La herramienta devuelve: {"clientes": [{"id": 101, "nombre": "Juan Pérez"}]}
→ El agente decide usar la herramienta: buscar_pedidos(cliente_id=101)
→ La herramienta devuelve: {"cliente_id": 101, "cliente": "Juan Pérez", "pedidos": 1, "cancelados": 0, "total": 7600, ...}
Respuesta: "Juan Pérez tiene un pedido:

- **ID:** 1001
- **Fecha:** 15 de agosto de 2026
- **Estado:** Entregado
- **Total:** $7.600

No hay pedidos cancelados. Si necesitas más información, házmelo saber."
```

## 1. Las herramientas

[tools.py](tools.py) tiene 3 herramientas de solo lectura sobre una base SQLite que simula la de una tienda:

| Tool | Recibe | Devuelve | Error que puede devolver |
|---|---|---|---|
| `buscar_cliente` | nombre o parte del nombre | lista de `{id, nombre}` | sin coincidencias · varias coincidencias (`aviso`) |
| `buscar_pedidos` | `cliente_id` | cantidad, total, cancelados, último pedido y lista de pedidos | el cliente no existe |
| `detalle_pedido` | `pedido_id` | fecha, estado, productos y total | el pedido no existe |

**El docstring es la interfaz con el LLM.** El modelo decide qué herramienta usar leyendo solo su nombre, su docstring y la descripción de cada argumento. Por eso los docstrings dicen **cuándo** usar cada una, no solo qué hacen ("usala cuando el usuario nombra a un cliente pero no da su id"), y un test verifica que todas los tengan.

**Las herramientas no lanzan excepciones: devuelven el error como texto.** Si `buscar_pedidos(999)` lanzara una excepción, el agente se cortaría. Devolviendo `"Error: el cliente 999 no existe. Si tenes el nombre, buscalo con buscar_cliente."`, el modelo lee el mensaje y decide qué hacer. Es lo que pide el criterio de **ciclo de retorno**, y se ve en el escenario 3.

**Los datos están armados para los escenarios**, no son volumen:

| Cliente | Para qué está |
|---|---|
| Ana López (102), 3 pedidos, $14.500 | el ejemplo de la consigna |
| Carlos (103) y Marta (104) García | dos clientes con el mismo apellido: obliga a pedir aclaración |
| Carlos García, último pedido cancelado | el total no suma los cancelados; y "¿y el anterior?" usa la memoria |
| Lucía Fernández (105), sin pedidos | el caso vacío |

**Async.** Las tools son funciones normales: cuando el grafo async las ejecuta, LangChain las corre en otro hilo, así que no bloquean el event loop.

## 2. El estado y el grafo

[agent.py](agent.py) arma el grafo en 6 líneas:

```python
graph = StateGraph(AgentState)
graph.add_node("agent", call_model)
graph.add_node("tools", ToolNode(TOOLS))
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)  # si pidió tools va a "tools"; si no, termina
graph.add_edge("tools", "agent")  # después de cada tool vuelve al modelo: este es el ciclo
```

Y así queda, dibujado por LangGraph a partir del grafo real con `graph.get_graph().draw_mermaid()` (solo quitamos el bloque `config` del principio):

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	agent(agent)
	tools(tools<hr/><small><em>__tools = buscar_cliente, buscar_pedidos, detalle_pedido</em></small>)
	__end__([<p>__end__</p>]):::last
	__start__ --> agent;
	agent -.-> __end__;
	agent -.-> tools;
	tools --> agent;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

| Pieza | Qué es |
|---|---|
| `AgentState(MessagesState)` | el estado es la lista de mensajes. `MessagesState` trae el reducer `add_messages`: cada nodo **agrega** mensajes en lugar de pisar la lista |
| `agent` | llama al LLM con `bind_tools(TOOLS)`. Devuelve una respuesta o un pedido de tool |
| `tools_condition` | si el último mensaje tiene `tool_calls`, va a `tools`; si no, termina. No hay `if/else` nuestro: decide el modelo |
| `tools` | `ToolNode` ejecuta las tools pedidas y agrega el resultado como `ToolMessage`. Si el LLM manda argumentos inválidos, devuelve el error como mensaje en vez de cortar |
| `tools → agent` | la arista que cierra el ciclo ReAct |

**¿Por qué `add_messages` y no `operator.add`?** La guía de la consigna menciona `operator.add` como reducer de la lista de mensajes. Los dos agregan los mensajes nuevos al final, pero `operator.add` los suma a ciegas: si un mensaje con el mismo id vuelve a llegar (por ejemplo, al reanudar una conversación desde el checkpointer), queda duplicado. `add_messages` compara por id y reemplaza en lugar de duplicar. Por eso es el reducer que trae `MessagesState`, y el que usamos al heredar de él.

**Límite de pasos.** Cada pregunta corre con `recursion_limit = 10`. Si el modelo pidiera tools sin parar, LangGraph corta con `GraphRecursionError` y `main.py` muestra un error claro en lugar de gastar API sin fin.

**Estado sucio.** El historial crece con cada turno. Antes de cada llamada, `trim_messages` deja solo los últimos ~4000 tokens, y empieza siempre en un mensaje del usuario: si el recorte cayera en el medio, podría quedar un pedido de tool sin su resultado, y la API lo rechaza.

## 3. La memoria

```mermaid
sequenceDiagram
    autonumber
    actor U as Usuario
    participant M as main.py
    participant G as Grafo
    participant S as checkpoints.db

    U->>M: "¿Cuántos pedidos tuvo el 102?" --thread demo-1
    M->>G: ainvoke(pregunta, thread_id=demo-1)
    G->>S: guarda el estado después de cada nodo
    G-->>U: "3 pedidos, $14.500"
    Note over M: el programa termina
    U->>M: "¿y el último?" --thread demo-1
    M->>G: ainvoke(pregunta, thread_id=demo-1)
    S-->>G: carga la conversación de demo-1
    G-->>U: "El último pedido es del 20/11..."
```

El checkpointer guarda una "foto" del estado después de cada nodo, identificada por `thread_id`. Cuando llega una pregunta nueva con el mismo `thread_id`, LangGraph carga esa foto y le agrega la pregunta: el modelo recibe toda la conversación.

Usamos `AsyncSqliteSaver`, la versión async de `SqliteSaver` (mismo paquete, `langgraph-checkpoint-sqlite`), porque el grafo se invoca con `ainvoke`. `main.py` guarda en el archivo `checkpoints.db`, que está en `.gitignore`. `run_demo.py` usa una base en memoria (`:memory:`) para que cada corrida de la demo arranque limpia y las trazas sean comparables.

## 4. Las trazas

[traza.py](traza.py) recorre los mensajes de la última pregunta y arma la traza: cada pedido de tool es una `accion`, cada resultado una `observacion`, y el final es la `respuesta`. Se guarda en dos formatos:

```json
{
  "thread_id": "02_multipaso",
  "pregunta": "¿Cuánto gastó Ana López en total y qué compró en su último pedido?",
  "pasos": [
    {"tipo": "accion", "tool": "buscar_cliente", "args": {"nombre": "Ana López"}},
    {"tipo": "observacion", "tool": "buscar_cliente", "resultado": "{\"clientes\": [{\"id\": 102, ...}]}"},
    {"tipo": "accion", "tool": "buscar_pedidos", "args": {"cliente_id": 102}},
    "...",
    {"tipo": "respuesta", "texto": "Ana López gastó un total de $14.500. ..."}
  ],
  "tool_calls": 3,
  "tokens": {"entrada": 2734, "salida": 116},
  "segundos": 6.68
}
```

El `.log` usa el formato del ejemplo de la consigna (`→ El agente decide usar la herramienta: ...`). Con memoria, el resultado del grafo trae **toda** la conversación; la traza toma solo desde la última pregunta, para que cada archivo muestre un turno.

## Manejo de errores

El mismo criterio que en las pre-entregas 1 y 2: reintentar solo lo que se arregla reintentando, y que nada termine en un traceback.

| Error | ¿Se reintenta? | Qué pasa |
|---|---|---|
| La tool no encuentra el dato (id inexistente, sin coincidencias) | Lo decide el agente | la tool devuelve `Error: ...` y el modelo reintenta por otro camino o pide el dato |
| Varios clientes con el mismo nombre | — | la tool devuelve un `aviso` y el agente pide aclaración |
| El LLM manda argumentos inválidos (un id que no es número) | Lo decide el agente | `ToolNode` devuelve el error como mensaje; el grafo no se corta |
| Rate limit (429), sin conexión, timeout, 5xx | Sí | `.with_retry()` con espera exponencial; el SDK tiene `max_retries=0` para no duplicar |
| API key inválida (401), request inválido (400) | No | `main.py` muestra `[error del proveedor] ...` |
| Falta una variable del `.env` | No | `[error de configuracion] Defini ANTHROPIC_API_KEY y ANTHROPIC_MODEL en el archivo .env` |
| Más de 10 pasos sin respuesta | No | `[error] el agente supero el limite de 10 pasos sin responder.` |

Salida real pidiendo un proveedor sin key configurada:

```text
$ python main.py "hola" --provider anthropic
[error de configuracion] Defini ANTHROPIC_API_KEY y ANTHROPIC_MODEL en el archivo .env
```

## Qué aprendimos

1. **El docstring es código.** El LLM no ve la implementación de una tool, solo su descripción. Decir *cuándo* usarla ("si no sabés el id, usá `buscar_cliente`") pesa más que describir qué hace.
2. **Un error bien escrito es una instrucción.** `"Error: el cliente 999 no existe. Si tenes el nombre, buscalo con buscar_cliente."` hizo que el agente se corrigiera solo en el escenario 3. Una excepción habría cortado todo.
3. **La memoria cambia qué se puede preguntar.** "Carlos" o "¿Y el anterior?" no son preguntas completas: solo funcionan porque el estado viaja con el `thread_id`.
4. **Más datos no es más diálogo.** Sumar 50 clientes no abre conversaciones nuevas; un pedido cancelado o dos clientes con el mismo apellido, sí. Los datos se diseñan para los escenarios.
5. **Un nombre de archivo puede romper un import.** El módulo de trazas iba a llamarse `trace.py`, pero `trace` ya existe en la librería estándar de Python y el test importaba el equivocado. Por eso se llama `traza.py`.

> **Ojo con leer estas trazas como una evaluación.** Son 8 preguntas corridas una vez: muestran que el agente *puede* resolver cada caso, no con qué frecuencia lo hace. Un LLM puede elegir otro camino en otra corrida. Para medirlo en serio haría falta un set de 20 o 30 preguntas con las tools esperadas, corrido varias veces.

**Qué haríamos después:** ese set de evaluación (tasa de acierto de tools y de respuestas, con n); un escenario que pregunte el total de Carlos, para ver si el agente aclara que no suma el pedido cancelado; resumir el historial viejo en lugar de solo recortarlo.

## Costos

Los precios cambian: estos son aproximados y conviene revisarlos en [openai.com/api/pricing](https://openai.com/api/pricing).

| Qué | Tokens (reales, de las trazas) | Costo aproximado con `gpt-4o-mini` |
|---|---|---|
| Una corrida de `run_demo.py` (8 preguntas) | 13.015 de entrada · 595 de salida | ≈ USD 0,002 |
| Una pregunta con 3 tools | ≈ 2.700 de entrada · 110 de salida | ≈ USD 0,0005 |

La entrada pesa mucho más que la salida porque cada vuelta del ciclo le vuelve a mandar al modelo el system prompt, las definiciones de las tools y todo lo anterior. Es el costo de razonar en varios pasos.

## Reproducir

**Necesitás:** Python 3.12 y una API key de OpenAI (o de Anthropic, o de un proveedor compatible con OpenAI como DeepSeek).

```bash
git clone https://github.com/javi2481/pre-entrega-5-agente-langgraph.git
cd pre-entrega-5-agente-langgraph
python -m venv .venv             # o: py -3.12 -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env             # en Windows (PowerShell): Copy-Item .env.example .env
```

Completar en `.env` la key y el modelo (ver [Variables de entorno](#variables-de-entorno)). Después:

| Comando | Qué hace |
|---|---|
| `python main.py "¿Cuántos pedidos tuvo el cliente 102?" --thread demo-1` | Una pregunta; la conversación queda guardada en `checkpoints.db` |
| `python main.py "¿Y el último?" --thread demo-1` | Sigue la misma conversación |
| `python main.py "Hola" --provider anthropic` | Usa otro proveedor sin tocar el `.env` |
| `python run_demo.py` | Corre los 5 escenarios y regenera `traces/` |
| `python seed_db.py` | Recrea la base de la tienda (las tools la crean solas si falta) |
| `python -m pytest` | Corre los 43 tests (no usa ninguna API, no hace falta el `.env`) |

## Variables de entorno

| Variable | Descripción |
|---|---|
| `LLM_PROVIDER` | `openai` o `anthropic` (por defecto `openai`) |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | Key y modelo de OpenAI (por ejemplo `gpt-4o-mini`) |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` | Key y modelo de Anthropic |
| `OPENAI_BASE_URL` | Opcional: otro proveedor compatible con OpenAI |
| `LLM_MAX_TOKENS` | Tokens máximos por respuesta (por defecto 1024) |
| `LLM_TIMEOUT` | Segundos máximos por llamada al modelo (por defecto 60) |
| `LLM_TEMPERATURE` | Opcional. Sin definir, no se envía |

Solo son obligatorias la key y el modelo del proveedor que se use.

**Con DeepSeek** (u otro proveedor compatible con OpenAI):

```text
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_MODEL=deepseek-chat
```

Con un `OPENAI_BASE_URL` definido, el límite de tokens se manda también como `max_tokens`: `ChatOpenAI` envía `max_completion_tokens`, que DeepSeek ignora sin avisar.

## Estructura del repositorio

```text
.
├── seed_db.py              # crea data/tienda.db con los datos de la demo
├── tools.py                # las 3 herramientas (@tool) que consultan la base
├── llm.py                  # build_model(): elige el proveedor desde el .env
├── agent.py                # AgentState, el grafo ReAct y run_config()
├── main.py                 # preguntar desde la consola, con memoria en checkpoints.db
├── traza.py                # arma y guarda la traza ReAct (.json y .log)
├── run_demo.py             # corre los 5 escenarios y genera traces/
├── traces/                 # trazas reales de la demo
├── tests/
│   ├── fakes.py            # LLM falso con respuestas guionadas
│   ├── conftest.py         # base SQLite temporal para cada test
│   ├── test_tools.py
│   ├── test_agent.py
│   ├── test_llm.py
│   ├── test_memoria.py
│   └── test_traza.py
├── .github/workflows/
│   └── tests.yml           # corre pytest en cada push y PR
├── .env.example            # plantilla de variables de entorno (sin secretos)
├── pyproject.toml          # configuración de pytest
├── requirements.txt
├── requirements-dev.txt    # + pytest y pytest-asyncio
└── README.md
```

```mermaid
flowchart LR
    ENV[(".env")] --> LLM["llm.py"]
    SEED["seed_db.py"] --> DB[("data/tienda.db")]
    DB --> TOOLS["tools.py"]
    LLM --> AG["agent.py"]
    TOOLS --> AG
    AG --> MAIN["main.py"]
    AG --> DEMO["run_demo.py"]
    MAIN --> CK[("checkpoints.db")]
    DEMO --> TR["traza.py"]
    TR --> TRACES[("traces/")]

    classDef config fill:#f3f4f6,stroke:#6b7280,color:#1f2937
    classDef datos fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef codigo fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef salida fill:#dcfce7,stroke:#16a34a,color:#14532d

    class ENV config
    class DB datos
    class SEED,TOOLS,LLM,AG,MAIN,DEMO,TR codigo
    class CK,TRACES salida
```

## Convenciones del proyecto

- **Un archivo por pieza de la consigna:** herramientas, modelo, grafo, memoria (en `main.py`) y trazas, cada uno con su archivo.
- **Cada archivo explica arriba** qué hace, qué lee, qué deja y cómo se corre.
- **Código simple:** funciones directas, sin capas de más. Los valores que son decisiones (`RECURSION_LIMIT`, `MAX_CONTEXT_TOKENS`) son constantes con nombre al principio del archivo.
- **Las keys solo en `.env`**, nunca en el código ni en Git. Si falta una variable, el programa lo dice.
- **Tests sin red ni keys:** el LLM es falso y la base es temporal. Se escriben antes que el código.
- **Las trazas del repo son corridas reales**, no ejemplos escritos a mano.

## Glosario rápido

| Término | Qué significa |
|---|---|
| **Agente** | Un LLM que decide qué acciones tomar (qué herramientas usar) para responder |
| **ReAct** | *Reasoning + Acting*: el ciclo pensar → actuar (usar una tool) → observar el resultado → volver a pensar |
| **Tool / herramienta** | Una función que el LLM puede pedir que se ejecute; la ejecuta el código, no el modelo |
| **StateGraph** | El grafo de LangGraph: nodos (pasos) unidos por aristas, que comparten un estado |
| **MessagesState** | Un estado que es una lista de mensajes, con un reducer que agrega en vez de pisar |
| **Reducer** | La regla que define cómo se combina lo que devuelve un nodo con el estado actual |
| **tools_condition** | La arista condicional que manda a `tools` si el modelo pidió una herramienta, o termina |
| **Checkpointer** | Guarda una foto del estado después de cada nodo, para recuperarla después |
| **thread_id** | El identificador de una conversación: el checkpointer guarda un historial por cada uno |
| **recursion_limit** | El máximo de pasos que puede dar el grafo en una invocación |
| **Traza** | El registro paso a paso de lo que hizo el agente |

## Créditos

- [LangGraph](https://github.com/langchain-ai/langgraph): `StateGraph`, `ToolNode`, `tools_condition` y `AsyncSqliteSaver`.
- [LangChain](https://github.com/langchain-ai/langchain): `@tool`, `trim_messages`, `ChatOpenAI` y `ChatAnthropic`.
- [OpenAI](https://platform.openai.com/): el modelo usado en las corridas de este README.
