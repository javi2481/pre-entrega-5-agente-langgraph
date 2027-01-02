# Agente de razonamiento cíclico con memoria persistente

**Pre-entrega 5 · AI Engineering (Coderhouse) · Rodolfo Javier Berrone · 2026**

Un agente ReAct con LangGraph que responde preguntas sobre los clientes y pedidos de una tienda. Decide solo qué herramienta usar, mira el resultado y vuelve a decidir hasta poder responder. Recuerda la conversación por `thread_id`, aunque se cierre el programa.

**La consigna, en una línea:** un `StateGraph` que herede de `MessagesState`, con nodo de modelo, nodo de herramientas y `tools_condition`; al menos una tool propia con `@tool`; persistencia con `SqliteSaver` por `thread_id`; una prueba donde la tool se use 2 o más veces con `recursion_limit` definido; y la traza ReAct en JSON o log.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C)
![SQLite](https://img.shields.io/badge/memoria-AsyncSqliteSaver-003B57?logo=sqlite&logoColor=white)
![Tests](https://img.shields.io/badge/tests-45%20sin%20API%20keys-16a34a)

## Cómo funciona

Qué archivo hace cada cosa y cómo se conectan:

```mermaid
flowchart LR
    U(["Usuario"]) --> MAIN["main.py<br/>pregunta + --thread"]
    DEMO["run_demo.py<br/>5 escenarios"]

    MAIN --> AG["agent.py<br/>build_graph()"]
    DEMO --> AG
    ENV[(".env<br/>API key")] --> LLM["llm.py<br/>build_model()"]
    LLM --> AG
    AG --> TOOLS["tools.py<br/>3 herramientas @tool"]
    SEED["seed_db.py"] --> DB[("data/tienda.db<br/>clientes · pedidos · items")]
    TOOLS --> DB

    MAIN <--> CK[("checkpoints.db<br/>memoria por thread_id")]
    DEMO --> TR["traza.py"]
    MAIN -->|"--traza"| TR
    TR --> TRACES[("traces/<br/>*.json · *.log")]

    classDef entrada fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef codigo fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef datos fill:#dcfce7,stroke:#16a34a,color:#14532d

    class U,MAIN,DEMO entrada
    class AG,LLM,TOOLS,SEED,TR codigo
    class ENV,DB,CK,TRACES datos
```

| Archivo | Rol |
|---|---|
| [main.py](main.py) | Hace una pregunta desde la consola y guarda la conversación en `checkpoints.db`; con `--traza`, también la traza |
| [agent.py](agent.py) | El grafo ReAct: estado, nodo del modelo, nodo de tools y el ciclo entre ellos |
| [llm.py](llm.py) | Crea el modelo (OpenAI o Anthropic) a partir del `.env`, sin reintentos del SDK |
| [tools.py](tools.py) | `buscar_cliente`, `buscar_pedidos` y `detalle_pedido`, sobre la base SQLite |
| [seed_db.py](seed_db.py) | Crea `data/tienda.db` con los datos de la demo (las tools la crean solas si falta) |
| [run_demo.py](run_demo.py) | Corre los escenarios contra el LLM real y guarda las trazas |
| [traza.py](traza.py) | Convierte los mensajes de una corrida en la traza ReAct (`.json` y `.log`) |

Y adentro de `agent.py`, el ciclo ReAct:

```mermaid
flowchart TD
    S([START]) --> A["agent<br/>LLM con bind_tools()"]
    A --> C{"tools_condition<br/>¿pidió una tool?"}
    C -->|sí| T["tools<br/>ToolNode ejecuta la tool"]
    T -->|"vuelve con el resultado"| A
    C -->|no| E([END: responde])

    classDef nodo fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef decision fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class A,T nodo
    class C decision
```

- **El estado** es `AgentState(MessagesState)`: la lista de mensajes de la conversación.
- **El modelo decide.** No hay `if/else` nuestro: `tools_condition` mira si el último mensaje pide una tool.
- **`recursion_limit = 10`**: si el modelo pidiera tools sin parar, el grafo corta.
- **Si un turno se cortó a mitad de camino**, `reparar_hilo()` cierra las tool calls pendientes con un `ToolMessage` de error antes de la pregunta siguiente. Sin eso, el proveedor rechazaría el hilo.
- **Antes de cada llamada** al modelo, `trim_messages` recorta el historial viejo, para que el contexto no crezca sin límite.

## Una traza real

El ejemplo de la consigna. Las dos preguntas usan el mismo `thread_id`, y la segunda no dice de quién habla ([turno 1](traces/05_ejemplo_consigna_turno1.log), [turno 2](traces/05_ejemplo_consigna_turno2.log)). Los JSON y la última respuesta están abreviados con `...`:

```text
Usuario: "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?"
→ El agente decide usar la herramienta: buscar_pedidos(cliente_id=102)
→ La herramienta devuelve: {"cliente_id": 102, "cliente": "Ana López", "pedidos": 3, "cancelados": 0, "total": 14500, "ultimo_pedido_id": 1003, ...}
Respuesta: "El cliente 102, Ana López, tuvo 3 pedidos en total, con un gasto acumulado de $14.500."

Usuario: "¿Y el último?"
→ El agente decide usar la herramienta: detalle_pedido(pedido_id=1003)
→ La herramienta devuelve: {"id": 1003, "cliente_id": 102, "fecha": "2026-11-20", "estado": "en camino", "items": [...], "total": 7000}
Respuesta: "El último pedido del cliente 102 fue realizado el 20 de noviembre de 2026. Su estado es "en camino" y tuvo un total de $7.000. ..."
```

Y el ciclo de retorno: el id no existe, la tool devuelve un error y el agente lo corrige solo ([traces/03](traces/03_error_y_reintento.log)):

```text
Usuario: "Pasame los pedidos del cliente 999, creo que se llama Juan Pérez."
→ El agente decide usar la herramienta: buscar_pedidos(cliente_id=999)
→ La herramienta devuelve: Error: el cliente 999 no existe. Si tenes el nombre, buscalo con buscar_cliente.
→ El agente decide usar la herramienta: buscar_cliente(nombre='Juan Pérez')
→ La herramienta devuelve: {"clientes": [{"id": 101, "nombre": "Juan Pérez"}]}
→ El agente decide usar la herramienta: buscar_pedidos(cliente_id=101)
→ La herramienta devuelve: {"cliente_id": 101, "cliente": "Juan Pérez", "pedidos": 1, ...}
```

Y la memoria después de cerrar el programa. Son dos ejecuciones separadas de `main.py`, que solo comparten el archivo `checkpoints.db` ([ejecución 1](traces/06_reinicio_ejecucion1.log), [ejecución 2](traces/06_reinicio_ejecucion2.log)):

```bash
python main.py "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?" --thread 06_reinicio --traza 06_reinicio_ejecucion1
python main.py "¿Y el último?" --thread 06_reinicio --traza 06_reinicio_ejecucion2
```

La segunda no dice de qué cliente habla, y el agente llama directo a `detalle_pedido(pedido_id=1003)`: ese id salió de la primera ejecución.

## Evidencias por criterio de la consigna

| Requisito | Dónde | Evidencia |
|---|---|---|
| `StateGraph` que hereda de `MessagesState` | `AgentState` en [agent.py](agent.py) | `tests/test_agent.py` |
| Nodo de modelo + `ToolNode` + `tools_condition` | `build_graph()` en [agent.py](agent.py) | `tests/test_agent.py` |
| LLM vinculado con `bind_tools()` | `build_graph()` en [agent.py](agent.py) | todas las trazas |
| Tool propia con `@tool` y docstring descriptivo | 3 tools en [tools.py](tools.py) | un test exige docstring y argumentos documentados |
| **Autonomía** (sin `if/else` manual) | `tools_condition` | [traces/01](traces/01_sin_herramientas.log): responde sin usar tools |
| **Multi-paso** (la tool se usa 2 o más veces) | [run_demo.py](run_demo.py) | [traces/02](traces/02_multipaso.log) y [03](traces/03_error_y_reintento.log): 3 tools cada una |
| **Ciclo de retorno** (reintenta o pide aclaración) | las tools devuelven `Error:` o un `aviso` | [traces/03](traces/03_error_y_reintento.log) reintenta · [04 turno 1](traces/04_ambiguedad_y_memoria_turno1.log) pregunta a cuál García se refiere |
| `recursion_limit` definido | `RECURSION_LIMIT = 10` en [agent.py](agent.py) | test que corta un bucle infinito · test que sigue el mismo hilo después del corte |
| **Persistencia por `thread_id`** | `AsyncSqliteSaver` en [main.py](main.py) | `tests/test_memoria.py` · trazas 04 y 05 · traza 06: [ejecución 1](traces/06_reinicio_ejecucion1.log) y [ejecución 2](traces/06_reinicio_ejecucion2.log), con el programa cerrado en el medio |
| Traza en `.json` o log | [traza.py](traza.py) | [traces/](traces/): 10 preguntas reales |
| Python 3.12, type hints, asyncio | todo el repo | el grafo se invoca con `ainvoke` |
| Sin API keys en el repo | `.env` en [.gitignore](.gitignore) | [.env.example](.env.example) |

Los 45 tests no usan ninguna API: el LLM es falso ([tests/fakes.py](tests/fakes.py)) y la base se crea en una carpeta temporal. Corren en [GitHub Actions](.github/workflows/tests.yml) en cada push.

## Decisiones

- **Las tools devuelven el error como texto, no como excepción.** `"Error: el cliente 999 no existe. Si tenes el nombre, buscalo con buscar_cliente."` hace que el modelo se corrija solo; una excepción cortaría el agente.
- **`AsyncSqliteSaver` en lugar de `SqliteSaver`.** Es la versión async del mismo paquete (`langgraph-checkpoint-sqlite`), porque el grafo se invoca con `ainvoke`.
- **`add_messages` y no `operator.add`.** Los dos agregan mensajes al final, pero `operator.add` duplica un mensaje que vuelve a llegar con el mismo id; `add_messages` lo reemplaza. Es el reducer que ya trae `MessagesState`.
- **Los datos están armados para los escenarios:** Ana López (102) es el ejemplo de la consigna; dos clientes García obligan a pedir aclaración; Carlos García tiene un pedido cancelado, que no suma al total.
- **Reintentos solo de errores transitorios** (rate limit, red, 5xx). Una key inválida no se reintenta: `main.py` la muestra como error, sin traceback.

> Las trazas son una corrida por escenario: muestran que el agente *puede* resolver cada caso, no con qué frecuencia lo hace. Para medirlo haría falta un set de 20 o 30 preguntas corrido varias veces.

**Costo de la demo** (`run_demo.py`)**:** 13.015 tokens de entrada y 595 de salida en total (los cuenta cada traza), unos USD 0,002 con `gpt-4o-mini`.

## Cómo correrlo

Necesitás Python 3.12 y una API key de OpenAI (o de Anthropic).

```bash
git clone https://github.com/javi2481/pre-entrega-5-agente-langgraph.git
cd pre-entrega-5-agente-langgraph
python -m venv .venv
.venv\Scripts\activate           # en macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env             # y completar OPENAI_API_KEY
```

| Comando | Qué hace |
|---|---|
| `python main.py "¿Cuántos pedidos tuvo el cliente 102?" --thread demo-1` | Una pregunta; la conversación queda en `checkpoints.db` |
| `python main.py "¿Y el último?" --thread demo-1` | Sigue la misma conversación |
| `python main.py "Hola" --provider anthropic` | Usa otro proveedor sin tocar el `.env` |
| `python main.py "Hola" --traza prueba` | Además guarda la traza en `traces/prueba.json` y `.log` |
| `python run_demo.py` | Corre los 5 escenarios y regenera `traces/` |
| `python -m pytest` | Corre los 45 tests (no necesita el `.env`) |

Variables del `.env`: `LLM_PROVIDER` (`openai` o `anthropic`), `OPENAI_API_KEY` / `OPENAI_MODEL`, `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL`, y opcionales `OPENAI_BASE_URL` (para DeepSeek u otro compatible), `LLM_MAX_TOKENS`, `LLM_TIMEOUT` y `LLM_TEMPERATURE`. Solo son obligatorias la key y el modelo del proveedor que uses.
