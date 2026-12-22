"""El analista elige la operación y delega la aritmética a Python."""
from typing import Literal
from state import Contrato, Estado, Investigacion, Metricas
from tools.analysis import calcular_metricas


class PlanAnalisis(Contrato):
    operacion: Literal["resumen", "pedir_detalle"]


PROMPT = """Sos el analista. Para un informe por producto necesitás los artículos
del último pedido válido. Si hay pedidos válidos y faltan esos artículos, elegí
pedir_detalle. En cualquier otro caso elegí resumen. No inventes resultados."""


async def analizar(s: Estado, planificador=None) -> dict:
    datos = Investigacion.model_validate(s["investigacion"])
    contexto = {"por_producto": s["consulta"]["producto"], "validos": len(datos.validos),
                "hay_detalle": bool(datos.items)}
    falta = contexto["por_producto"] and contexto["validos"] and not contexto["hay_detalle"]
    if planificador is not None:
        plan = await planificador.ainvoke([("system", PROMPT), ("human", str(contexto))])
        if plan.operacion == "pedir_detalle" and falta:
            return {"correccion": "detalle", "motivo": "Faltan los artículos para comparar precios."}
    elif falta:
        return {"correccion": "detalle", "motivo": "Faltan los artículos para comparar precios."}
    metricas = await calcular_metricas.ainvoke({"datos": s["investigacion"]})
    return {"analisis": Metricas.model_validate(metricas).model_dump(), "correccion": "",
            "motivo": "Calculé el resumen excluyendo cancelaciones."}
