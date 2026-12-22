"""El LLM propone la ruta. El estado y el validador limitan qué puede aprobar."""
from state import Estado, Ruta

MAX_DECISIONES = 9
PROMPT = """Coordinás un informe comercial. Elegí la próxima intervención según el estado.
Si falta el cliente investigá. Si faltan artículos pedí investigación adicional.
Si hay datos sin métricas, o hay que recalcular, delegá en el analista.
Con métricas completas pasá por validar. Solo finalizá con validación positiva.
Si se necesita información del usuario elegí aclarar. Nunca hagas cálculos."""


def ruta_local(s: Estado) -> Ruta:
    if s["aclaracion"]:
        return "aclarar"
    if s["validado"]:
        return "finalizar"
    if not s["investigacion"] or s["correccion"] == "detalle":
        return "investigador"
    if not s["analisis"] or s["correccion"] == "recalcular":
        return "analista"
    return "validar"


async def supervisar(s: Estado, router=None) -> dict:
    paso = s["pasos"] + 1
    if paso > MAX_DECISIONES:
        return {"siguiente": "aclarar", "aclaracion": "No pude verificar el informe a tiempo.",
                "motivo": "Límite de delegaciones alcanzado."}
    ruta = ruta_local(s)
    motivo = f"Paso {paso}. Siguiente intervención: {ruta}."
    if router is not None and ruta != "aclarar":
        resumen = {"pregunta": s["pregunta"], "investigado": bool(s["investigacion"]),
                   "calculado": bool(s["analisis"]), "correccion": s["correccion"],
                   "validado": s["validado"]}
        propuesta = await router.ainvoke([("system", PROMPT), ("human", str(resumen))])
        # Puede pedir una segunda investigación o un recálculo. Nunca salta controles.
        permitidas = {ruta}
        if ruta == "validar":
            permitidas.add("analista")
        if ruta == "analista" and s["consulta"]["producto"] and not s["investigacion"]["items"]:
            if any(p["estado"] != "cancelado" for p in s["investigacion"]["pedidos"]):
                permitidas.add("investigador")
        if propuesta.siguiente in permitidas:
            ruta = propuesta.siguiente
            motivo = f"Paso {paso}. El supervisor eligió {ruta}."
        else:
            motivo = f"Paso {paso}. Se descartó {propuesta.siguiente} por faltar un control. Sigue {ruta}."
    cambio = {"siguiente": ruta, "pasos": paso, "motivo": motivo}
    if ruta == "investigador" and s["investigacion"]:
        cambio["correccion"] = "detalle"
    return cambio


def enrutar(s: Estado) -> Ruta:
    return s["siguiente"]
