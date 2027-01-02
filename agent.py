"""Agente ReAct con LangGraph: el modelo decide si llama a una tool, ve el resultado
y vuelve a decidir, hasta que responde sin pedir mas tools.

    START -> agent -> (pidio tools?) -> tools -> agent -> ... -> END

Lo usan main.py y run_demo.py.
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from llm import TRANSIENT_ERRORS
from tools import TOOLS

# Techo de pasos del grafo por pregunta, para no gastar API en un bucle infinito
RECURSION_LIMIT = 10

# Cuanto historial se le manda al modelo como maximo (en tokens aproximados)
MAX_CONTEXT_TOKENS = 4000

SYSTEM_PROMPT = """Sos el asistente de una tienda de tecnologia. Respondes preguntas sobre \
clientes y pedidos usando las herramientas disponibles.

Reglas:
- No inventes datos: todo numero o producto tiene que salir de una herramienta.
- Si una herramienta devuelve "Error:", lee el mensaje y proba otro camino \
(por ejemplo, buscar al cliente por nombre) o pedile al usuario el dato que falta.
- Si hay varios clientes con el mismo nombre, pregunta a cual se refiere antes de seguir.
- Responde en espanol, corto, con los montos en pesos (ejemplo: $14.500)."""


class AgentState(MessagesState):
    """El estado del agente es la lista de mensajes de la conversacion.
    MessagesState ya trae el reducer add_messages: los mensajes nuevos se agregan, no pisan."""


def build_graph(
    model: BaseChatModel,
    checkpointer: BaseCheckpointSaver | None = None,
    retry_backoff: bool = True,
    max_context_tokens: int = MAX_CONTEXT_TOKENS,
) -> CompiledStateGraph:
    """Arma el grafo agent <-> tools. Sin checkpointer, el agente no recuerda entre llamadas."""
    model_with_tools = model.bind_tools(TOOLS).with_retry(
        retry_if_exception_type=TRANSIENT_ERRORS,
        wait_exponential_jitter=retry_backoff,
    )

    async def call_model(state: AgentState) -> dict:
        # Recorta el historial viejo; empieza siempre en un mensaje del usuario
        # para no dejar una tool call separada de su resultado.
        recent = trim_messages(
            state["messages"],
            max_tokens=max_context_tokens,
            token_counter=count_tokens_approximately,
            strategy="last",
            start_on="human",
        )
        response = await model_with_tools.ainvoke([SystemMessage(SYSTEM_PROMPT)] + recent)
        return {"messages": [response]}

    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)  # si pidio tools va a "tools"; si no, termina
    graph.add_edge("tools", "agent")  # despues de cada tool vuelve al modelo: este es el ciclo
    return graph.compile(checkpointer=checkpointer)


def run_config(thread_id: str = "default") -> dict:
    """Config de cada invocacion: el thread_id identifica la conversacion."""
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}


async def reparar_hilo(graph: CompiledStateGraph, config: dict) -> None:
    """Si el turno anterior se corto antes de ejecutar las tools, cierra esas llamadas con un
    ToolMessage de error. Sin esto, el proveedor rechaza la pregunta siguiente del hilo."""
    estado = await graph.aget_state(config)
    mensajes = estado.values.get("messages", [])
    if not mensajes or not isinstance(mensajes[-1], AIMessage) or not mensajes[-1].tool_calls:
        return

    cierres = [
        ToolMessage(
            "Error: la consulta se interrumpio antes de ejecutar esta herramienta.",
            tool_call_id=llamada["id"],
            name=llamada["name"],
            status="error",
        )
        for llamada in mensajes[-1].tool_calls
    ]
    await graph.aupdate_state(config, {"messages": cierres}, as_node="tools")
