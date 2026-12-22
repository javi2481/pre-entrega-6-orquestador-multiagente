"""El LLM elige entre las rutas permitidas. Python fija cuáles son seguras en cada estado."""
from state import Estado, Ruta

MAX_DECISIONES = 9
PROMPT = """Sos el supervisor de un informe comercial. Coordinás, no calculás.
Recibís la pregunta del usuario, el estado del trabajo y las rutas permitidas.
Elegí UNA ruta de las permitidas y explicá en una frase por qué.
- investigador: pedir el detalle de artículos del último pedido. Solo si el usuario pregunta
  por un producto o artículo y ese detalle todavía no se consultó.
- analista: calcular las métricas.
- finalizar: es la opción por defecto. Elegila cuando lo que se preguntó figura en
  el_informe_incluye, o cuando la pregunta es general (informe, cuánto gastó, ticket promedio,
  porcentaje, última compra). Si pedidos_validos es 0, el informe ya explica que no hay
  pedidos: también es una respuesta completa.
- aclarar: SOLO si la pregunta pide un dato que no está en el_informe_incluye, por ejemplo otro
  período, comparar clientes, un ranking, un pedido puntual, cantidades de un producto, el
  producto más barato o datos de contacto. En razon escribí, para el usuario, una frase breve
  con la parte de la pregunta que el informe no responde. El informe se muestra igual.
Nunca elijas una ruta que no figure en rutas_permitidas."""


def ruta_local(s: Estado) -> Ruta:
    """Ruta por defecto. Se usa sin LLM y como respaldo cuando el modelo propone algo no permitido."""
    if s["aclaracion"]:
        return "aclarar"
    if s["validado"]:
        return "finalizar"
    if not s["investigacion"] or s["correccion"] == "detalle":
        return "investigador"
    if not s["analisis"] or s["correccion"] == "recalcular":
        return "analista"
    return "validar"


def rutas_permitidas(s: Estado) -> list[Ruta]:
    """Rutas seguras ahora. Nunca incluye finalizar sin validación. Con una sola, no se consulta al LLM."""
    base = ruta_local(s)
    if base == "aclarar":
        return [base]
    inv, q = s["investigacion"], s["consulta"]
    pendiente_detalle = bool(inv) and inv["detalle_id"] is None and not inv["items"] and \
        any(p["estado"] != "cancelado" for p in inv["pedidos"])
    if base == "finalizar":
        # Ya validado: puede cerrar, pedir aclaración o refinar con el detalle de artículos.
        permitidas = ["finalizar", "aclarar"]
        if pendiente_detalle and not q["producto"]:
            permitidas.append("investigador")
        return permitidas
    permitidas = [base]
    if base == "analista" and q["producto"] and pendiente_detalle:
        permitidas.append("investigador")
    return permitidas


def informe_incluye(s: Estado) -> list[str]:
    """Qué secciones contiene el informe calculado, sin importes ni datos del cliente."""
    m = s["analisis"]
    if not m:
        return []
    incluye = ["cantidad de pedidos válidos", "total gastado", "ticket promedio",
               "porcentaje del último pedido sobre el total", "último pedido válido (número e importe)",
               "pedidos cancelados excluidos"]
    if m.get("producto"):
        incluye.append("producto más caro del último pedido válido")
    return incluye


def situacion(s: Estado, permitidas: list[Ruta]) -> dict:
    """Lo único que ve el supervisor: la pregunta y banderas del estado, sin datos del cliente."""
    inv = s["investigacion"] or {}
    return {"pregunta": s["pregunta"], "rutas_permitidas": permitidas,
            "cliente_identificado": bool(inv), "pidio_producto": bool(s["consulta"] and s["consulta"]["producto"]),
            "detalle_de_articulos_consultado": bool(inv.get("items")),
            "metricas_calculadas": bool(s["analisis"]), "informe_validado": s["validado"],
            "pedidos_validos": len(s["analisis"]["ids"]) if s["analisis"] else None,
            "el_informe_incluye": informe_incluye(s), "ultima_correccion": s["correccion"]}


async def supervisar(s: Estado, router=None) -> dict:
    paso = s["pasos"] + 1
    if paso > MAX_DECISIONES:
        return {"siguiente": "aclarar", "aclaracion": "No pude verificar el informe a tiempo.",
                "motivo": "Límite de delegaciones alcanzado."}
    ruta = ruta_local(s)
    permitidas = rutas_permitidas(s)
    motivo = f"Paso {paso}. Siguiente intervención: {ruta}."
    cambio: dict = {}
    if router is not None and len(permitidas) > 1:
        propuesta = await router.ainvoke([("system", PROMPT), ("human", str(situacion(s, permitidas)))])
        if propuesta.siguiente in permitidas:
            ruta = propuesta.siguiente
            motivo = f"Paso {paso}. El supervisor eligió {ruta}: {propuesta.razon}"
            if ruta == "aclarar":
                cambio["aclaracion"] = propuesta.razon or "El informe disponible no responde esa pregunta."
        else:
            motivo = f"Paso {paso}. Se descartó {propuesta.siguiente} por no estar permitido. Sigue {ruta}."
    if ruta == "investigador" and s["investigacion"]:
        cambio["correccion"] = "detalle"
        if s["validado"]:
            # Refinamiento pedido después de validar: el detalle obliga a recalcular y revalidar.
            cambio.update(validado=False, analisis=None, consulta={**s["consulta"], "producto": True})
    return {**cambio, "siguiente": ruta, "pasos": paso, "motivo": motivo}


def enrutar(s: Estado) -> Ruta:
    return s["siguiente"]
