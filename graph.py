"""Grafo común a las entregas 6 y 7. La memoria y la aprobación se inyectan."""
import inspect
from functools import partial
from langchain_core.messages import HumanMessage, RemoveMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from pydantic import ValidationError
from langchain_core.exceptions import OutputParserException

from agents.analyst_agent import PlanAnalisis, analizar
from agents.research_agent import investigar
from state import Consulta, Decision, Estado
from supervisor import supervisar, enrutar
from validation import cerrar, validar


def registrar(agente: str, nodo):
    """Envuelve un nodo y anota en `contribuciones` qué aportó, sin cambiar su resultado."""
    async def envoltura(s):
        salida = nodo(s)
        if inspect.isawaitable(salida):
            salida = await salida
        aporte = (f"Respuesta final: {salida['respuesta']}" if salida.get("respuesta")
                  else salida.get("motivo") or salida.get("aclaracion") or "")
        entrada_nueva = {"agente": agente, "paso": s.get("pasos", 0), "aporte": aporte}
        return {**salida, "contribuciones": [entrada_nueva]}
    return envoltura


def entrada(pregunta: str) -> dict:
    """Reinicia los campos del turno. Solo se hereda el ID del último cliente resuelto."""
    return {"pregunta": pregunta, "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES),
            HumanMessage(content=pregunta)], "consulta": None, "investigacion": None,
            "analisis": None, "validado": False, "pasos": 0, "respuesta": "",
            "aprobado": None, "aclaracion": "", "correccion": "", "motivo": "",
            "contribuciones": None}


def config(hilo: str) -> dict:
    return {"configurable": {"thread_id": hilo}, "recursion_limit": 32}


def estructurado(modelo, esquema):
    if modelo is None:
        return None
    from llm import TRANSIENT_ERRORS
    return modelo.with_structured_output(esquema).with_retry(
        retry_if_exception_type=TRANSIENT_ERRORS + (ValidationError, OutputParserException),
        stop_after_attempt=2,
    )


def construir(modelo=None, memoria=None, aprobacion=None, analista=analizar):
    grafo = StateGraph(Estado)
    grafo.add_node("supervisor", registrar(
        "supervisor", partial(supervisar, router=estructurado(modelo, Decision))))
    grafo.add_node("investigador", registrar(
        "investigador", partial(investigar, extractor=estructurado(modelo, Consulta))))
    grafo.add_node("analista", registrar(
        "analista", partial(analista, planificador=estructurado(modelo, PlanAnalisis))))
    grafo.add_node("validar", registrar("validar", validar))
    grafo.add_node("sintesis", registrar("sintesis", cerrar))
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
    for especialista in ("investigador", "analista", "validar"):
        grafo.add_edge(especialista, "supervisor")
    grafo.add_edge("sintesis", END)
    return grafo.compile(checkpointer=memoria, name="Informe comercial")


def modelo_configurado(modo: str):
    if modo == "local":
        return None
    from llm import build_model
    return build_model(modo)
