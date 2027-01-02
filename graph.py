"""Grafo común a las entregas 6 y 7. La memoria y la aprobación se inyectan."""
import sqlite3
from functools import partial

import anthropic
import openai
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from pydantic import ValidationError
from langchain_core.exceptions import OutputParserException

from agents.analyst_agent import PlanAnalisis, analizar
from agents.research_agent import HERRAMIENTAS, investigar
from state import Consulta, Decision, Estado
from supervisor import supervisar, enrutar
from validation import cerrar, validar


def mensaje_de_error(exc: Exception) -> str:
    """Texto para el usuario. Nunca incluye el detalle técnico del error."""
    if isinstance(exc, sqlite3.Error):
        causa = "no pude leer la base de datos de la tienda."
    elif isinstance(exc, (openai.AuthenticationError, anthropic.AuthenticationError)):
        # Esperar no lo arregla: hay que corregir la clave.
        return ("No pude completar el informe: el servicio del modelo de lenguaje rechazó la clave. "
                "Revisá la configuración antes de volver a intentar.")
    elif isinstance(exc, (openai.APIError, anthropic.APIError, ValidationError, OutputParserException)):
        causa = "el modelo de lenguaje no respondió o devolvió una respuesta inválida."
    else:
        causa = "ocurrió un error inesperado."
    return f"No pude completar el informe: {causa} Intentá de nuevo en unos minutos."


def resultado_de_error(agente: str, exc: Exception) -> dict:
    """Lo que devuelve un nodo que falló. Los reintentos ya se agotaron en estructurado()."""
    mensaje = mensaje_de_error(exc)
    motivo = f"Falló {agente}: {type(exc).__name__}."
    if agente == "sintesis":
        # Es el último nodo: la respuesta se arma acá.
        return {"respuesta": mensaje, "messages": [AIMessage(content=mensaje)],
                "anterior": None, "motivo": motivo}
    # El supervisor va directo a la síntesis. Los especialistas vuelven al supervisor, que ve la aclaración.
    return {"aclaracion": mensaje, "siguiente": "aclarar", "motivo": motivo}


def con_registro(agente: str, nodo):
    """Devuelve un nodo que hace lo mismo que `nodo`, anota qué aportó en `contribuciones`
    y, si falla, devuelve un mensaje claro en vez de cortar el grafo."""
    async def nodo_con_registro(s):
        try:
            resultado = await nodo(s)
        except Exception as exc:
            resultado = resultado_de_error(agente, exc)

        # Qué aportó este agente: la respuesta final, o su motivo, o su aclaración.
        if resultado.get("respuesta"):
            aporte = "Respuesta final: " + resultado["respuesta"]
        else:
            aporte = resultado.get("motivo") or resultado.get("aclaracion") or ""

        nueva = {"agente": agente, "paso": s.get("pasos", 0), "aporte": aporte}
        resultado["contribuciones"] = s.get("contribuciones", []) + [nueva]
        return resultado
    return nodo_con_registro


def entrada(pregunta: str) -> dict:
    """Estado inicial de cada pregunta. Borra los campos del turno anterior.

    Solo se conserva `anterior`: el ID del último cliente resuelto, para las preguntas de seguimiento.
    """
    return {"pregunta": pregunta,
            # Se borran los mensajes viejos y se deja solo la pregunta nueva.
            "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), HumanMessage(content=pregunta)],
            "consulta": None, "investigacion": None, "analisis": None,
            "validado": False, "pasos": 0, "respuesta": "", "aprobado": None,
            "aclaracion": "", "correccion": "", "motivo": "", "contribuciones": []}


def config(hilo: str) -> dict:
    return {"configurable": {"thread_id": hilo}, "recursion_limit": 32}


def estructurado(modelo, esquema):
    """El modelo responde con el esquema indicado y reintenta una vez si falla."""
    if modelo is None:
        return None
    from llm import TRANSIENT_ERRORS
    return modelo.with_structured_output(esquema).with_retry(
        retry_if_exception_type=TRANSIENT_ERRORS + (ValidationError, OutputParserException),
        stop_after_attempt=2,
    )


def con_herramientas(modelo):
    """El modelo puede pedir herramientas del investigador. Reintenta solo errores transitorios."""
    if modelo is None:
        return None
    from llm import TRANSIENT_ERRORS
    return modelo.bind_tools(HERRAMIENTAS).with_retry(
        retry_if_exception_type=TRANSIENT_ERRORS, stop_after_attempt=2)


def construir(modelo=None, memoria=None, aprobacion=None, analista=analizar):
    grafo = StateGraph(Estado)

    # Cada nodo recibe el modelo que le toca. Con modelo=None funcionan las reglas locales.
    nodo_supervisor = partial(supervisar, router=estructurado(modelo, Decision))
    nodo_investigador = partial(investigar, extractor=estructurado(modelo, Consulta),
                                agente=con_herramientas(modelo))
    nodo_analista = partial(analista, planificador=estructurado(modelo, PlanAnalisis))

    grafo.add_node("supervisor", con_registro("supervisor", nodo_supervisor))
    grafo.add_node("investigador", con_registro("investigador", nodo_investigador))
    grafo.add_node("analista", con_registro("analista", nodo_analista))
    grafo.add_node("validar", con_registro("validar", validar))
    grafo.add_node("sintesis", con_registro("sintesis", cerrar))

    final = "sintesis"
    if aprobacion is not None:
        grafo.add_node("aprobacion", aprobacion)
        grafo.add_edge("aprobacion", "sintesis")
        final = "aprobacion"

    grafo.add_edge(START, "supervisor")
    grafo.add_conditional_edges("supervisor", enrutar, {
        "investigador": "investigador", "analista": "analista", "validar": "validar",
        "aclarar": "sintesis", "finalizar": final,
    })
    # Los especialistas siempre vuelven al supervisor.
    for especialista in ("investigador", "analista", "validar"):
        grafo.add_edge(especialista, "supervisor")
    grafo.add_edge("sintesis", END)
    return grafo.compile(checkpointer=memoria, name="Informe comercial")


def modelo_configurado(modo: str):
    if modo == "local":
        return None
    from llm import build_model
    return build_model(modo)
