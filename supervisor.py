"""El LLM elige la ruta en cada paso. Python fija cuáles son seguras y veta las demás."""
from state import Estado, Ruta

MAX_DECISIONES = 9
PROMPT = """Sos el supervisor de un informe comercial. Coordinás, no calculás.
Recibís la pregunta del usuario, el estado del trabajo y las rutas permitidas.
Elegí UNA ruta de las permitidas y explicá en una frase por qué.
El flujo normal es investigador → analista → validar → finalizar. Seguilo salvo que tengas
un motivo claro para otra ruta.
- investigador: al principio, buscar al cliente y sus pedidos. Más adelante, pedir el detalle
  de artículos del último pedido, solo si el usuario pregunta por un producto o artículo y ese
  detalle todavía no se consultó.
- analista: calcular las métricas con los pedidos encontrados.
- validar: verificar las métricas contra los pedidos. Es obligatorio antes de finalizar.
- finalizar: cerrar con el informe validado. Elegila cuando lo que se preguntó figura en
  el_informe_incluye, o cuando la pregunta es general (informe, cuánto gastó, ticket promedio,
  porcentaje, última compra). Si pedidos_validos es 0, el informe ya explica que no hay
  pedidos: también es una respuesta completa.
- aclarar: cortar y explicarle al usuario qué falta. En razon escribí, para el usuario, una
  frase breve. Usala en dos casos:
  * Antes de identificar al cliente, solo si la pregunta no trata sobre las compras de un
    cliente de la tienda (un saludo u otro tema).
  * Con el informe validado, si la pregunta pide un dato que no está en el_informe_incluye,
    por ejemplo otro período, comparar clientes, un ranking, un pedido puntual, cantidades de
    un producto, el producto más barato o datos de contacto. El informe se muestra igual.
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


def hay_pedidos_validos(s: Estado) -> bool:
    """True si el cliente tiene al menos un pedido que no está cancelado."""
    for pedido in s["investigacion"]["pedidos"]:
        if pedido["estado"] != "cancelado":
            return True
    return False


def falta_detalle(s: Estado) -> bool:
    """True si todavía no se consultaron los artículos del último pedido válido."""
    investigacion = s["investigacion"]
    if not investigacion:
        return False
    if investigacion["detalle_id"] is not None or investigacion["items"]:
        return False
    return hay_pedidos_validos(s)


def rutas_permitidas(s: Estado) -> list[Ruta]:
    """Rutas seguras ahora. Nunca incluye finalizar sin validación. Con una sola (una corrección), no se consulta al LLM."""
    base = ruta_local(s)
    if base == "aclarar":
        return ["aclarar"]

    if base == "finalizar":
        # El informe ya está validado: se puede cerrar, aclarar o refinar con el detalle.
        permitidas = ["finalizar", "aclarar"]
        if falta_detalle(s) and not s["consulta"]["producto"]:
            permitidas.append("investigador")
        return permitidas

    if s["correccion"]:
        # La validación o el analista pidieron corregir: eso lo decide el código, no el modelo.
        return [base]

    if not s["investigacion"]:
        # Al inicio el modelo decide si la pregunta es sobre la tienda o hay que aclarar.
        return ["investigador", "aclarar"]

    # Pasos intermedios: calcular y validar los fija el código. Ofrecer "aclarar" acá llevó a
    # gpt-4o-mini a cortar informes válidos porque todavía no había métricas (ver README).
    permitidas = [base]
    if base == "analista" and s["consulta"]["producto"] and falta_detalle(s):
        # Puede pedir el detalle antes de calcular, en vez de esperar a que lo pida el analista.
        permitidas.append("investigador")
    return permitidas


def informe_incluye(s: Estado) -> list[str]:
    """Qué secciones contiene el informe calculado, sin importes ni datos del cliente."""
    metricas = s["analisis"]
    if not metricas:
        return []
    incluye = ["cantidad de pedidos válidos", "total gastado", "ticket promedio",
               "porcentaje del último pedido sobre el total", "último pedido válido (número e importe)",
               "pedidos cancelados excluidos"]
    if metricas.get("producto"):
        incluye.append("producto más caro del último pedido válido")
    return incluye


def situacion(s: Estado, permitidas: list[Ruta]) -> dict:
    """Lo único que ve el supervisor: la pregunta y datos generales, sin los datos del cliente."""
    investigacion = s["investigacion"] or {}
    consulta = s["consulta"] or {}
    metricas = s["analisis"]
    return {"pregunta": s["pregunta"],
            "rutas_permitidas": permitidas,
            "cliente_identificado": bool(investigacion),
            "pidio_producto": bool(consulta.get("producto")),
            "detalle_de_articulos_consultado": bool(investigacion.get("items")),
            "metricas_calculadas": bool(metricas),
            "informe_validado": s["validado"],
            "pedidos_validos": len(metricas["ids"]) if metricas else None,
            "el_informe_incluye": informe_incluye(s),
            "ultima_correccion": s["correccion"]}


async def supervisar(s: Estado, router=None) -> dict:
    paso = s["pasos"] + 1
    if paso > MAX_DECISIONES:
        return {"siguiente": "aclarar", "aclaracion": "No pude verificar el informe a tiempo.",
                "motivo": "Límite de delegaciones alcanzado."}

    ruta = ruta_local(s)
    permitidas = rutas_permitidas(s)
    motivo = f"Paso {paso}. Siguiente intervención: {ruta}."
    cambios = {}

    # Solo se le pregunta al LLM cuando hay más de una opción.
    if router is not None and len(permitidas) > 1:
        mensajes = [("system", PROMPT), ("human", str(situacion(s, permitidas)))]
        propuesta = await router.ainvoke(mensajes)
        if propuesta.siguiente in permitidas:
            ruta = propuesta.siguiente
            motivo = f"Paso {paso}. El supervisor eligió {ruta}: {propuesta.razon}"
            if ruta == "aclarar":
                cambios["aclaracion"] = propuesta.razon or "El informe disponible no responde esa pregunta."
        else:
            motivo = f"Paso {paso}. Se descartó {propuesta.siguiente} por no estar permitido. Sigue {ruta}."

    if ruta == "investigador" and s["investigacion"]:
        cambios["correccion"] = "detalle"
        if s["validado"]:
            # Pidió el detalle después de validar: hay que recalcular y validar de nuevo.
            consulta = dict(s["consulta"])
            consulta["producto"] = True
            cambios["validado"] = False
            cambios["analisis"] = None
            cambios["consulta"] = consulta

    cambios["siguiente"] = ruta
    cambios["pasos"] = paso
    cambios["motivo"] = motivo
    return cambios


def enrutar(s: Estado) -> Ruta:
    return s["siguiente"]
