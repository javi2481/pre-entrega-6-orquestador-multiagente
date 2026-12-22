"""Investigador. Solo tiene acceso a las herramientas de lectura de la PE5."""
import json
import re
from state import Consulta, Estado, Investigacion
from tools.research import buscar_cliente, buscar_pedidos, detalle_pedido, sin_acentos

PROMPT = """Sos el investigador de una tienda. Extraé nombre o identificador de cliente
solo si figura en la pregunta. No inventes IDs. Indicá continuacion si hace referencia
al cliente previo sin nombrarlo. Marcá producto si pide el producto más caro del
último pedido válido. No calcules importes ni decidas a qué nodo ir."""


def consulta_local(texto: str) -> Consulta:
    """Vocabulario limitado a los clientes de ejemplo. La consulta SQL decide si existen."""
    t = sin_acentos(texto)
    numero = re.search(r"\b(?:cliente|id)\s*#?\s*(\d+)\b", t)
    nombre = re.search(r"\b(?:ana(?: lopez)?|carlos(?: garcia)?|marta(?: garcia)?|"
                       r"juan(?: perez)?|lucia(?: fernandez)?|garcia|perez|lopez|fernandez)\b", t)
    sigue = bool(re.search(r"^(?:[¿ ]*y\b|.*\b(?:mismo cliente|ese cliente|su ultima|su ultimo)\b)", t))
    return Consulta(nombre=nombre[0] if nombre else None,
                    cliente_id=int(numero[1]) if numero else None,
                    continuacion=sigue, producto="producto" in t or "articulo" in t)


async def investigar(s: Estado, extractor=None) -> dict:
    if s["correccion"] == "detalle":
        datos = Investigacion.model_validate(s["investigacion"])
        pedido = datos.validos[0]
        bruto = await detalle_pedido.ainvoke({"pedido_id": pedido.id})
        if bruto.startswith("Error:"):
            return {"aclaracion": bruto}
        detalle = json.loads(bruto)
        if detalle["cliente_id"] != datos.cliente_id or detalle["id"] != pedido.id:
            return {"aclaracion": "El detalle no coincide con el cliente o pedido."}
        actualizado = Investigacion(**{**datos.model_dump(), "items": detalle["items"],
                                      "detalle_id": detalle["id"]})
        return {"investigacion": actualizado.model_dump(), "correccion": "",
                "motivo": f"Consulté los artículos del pedido {pedido.id}."}

    pregunta = s["pregunta"]
    q = (await extractor.ainvoke([("system", PROMPT), ("human", pregunta)])
         if extractor is not None else consulta_local(pregunta))
    cliente_id = q.cliente_id
    if cliente_id is not None and not re.search(rf"\b{cliente_id}\b", pregunta):
        return {"aclaracion": "Necesito confirmar el identificador del cliente."}
    if q.nombre:
        if sin_acentos(q.nombre) not in sin_acentos(pregunta):
            return {"aclaracion": "Necesito confirmar el nombre del cliente."}
        bruto = await buscar_cliente.ainvoke({"nombre": q.nombre})
        if bruto.startswith("Error:"):
            return {"aclaracion": bruto}
        opciones = json.loads(bruto)["clientes"]
        if cliente_id is not None:
            opciones = [c for c in opciones if c["id"] == cliente_id]
        if not opciones:
            return {"aclaracion": "El nombre y el ID no coinciden. ¿Cuál es el correcto?"}
        if len(opciones) > 1:
            return {"aclaracion": "¿A qué cliente te referís? " +
                    " o ".join(c["nombre"] for c in opciones) + "."}
        cliente_id = opciones[0]["id"]
    if cliente_id is None and q.continuacion:
        cliente_id = s.get("anterior")
    if cliente_id is None:
        return {"aclaracion": "Indicá el nombre o el ID de un cliente de la tienda."}
    bruto = await buscar_pedidos.ainvoke({"cliente_id": cliente_id})
    if bruto.startswith("Error:"):
        return {"aclaracion": bruto}
    r = json.loads(bruto)
    datos = Investigacion(cliente_id=cliente_id, cliente=r["cliente"],
                          pedidos=r["lista"], total=r["total"])
    return {"consulta": q.model_dump(), "investigacion": datos.model_dump(),
            "motivo": f"Encontré {len(datos.pedidos)} pedidos para {datos.cliente}."}
