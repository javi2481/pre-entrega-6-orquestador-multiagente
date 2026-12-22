"""Compara el cálculo con la fuente, incluso si el supervisor pidió finalizar."""
from langchain_core.messages import AIMessage
from pydantic import ValidationError
from state import Estado, Investigacion, Metricas
from tools.analysis import dos_decimales


async def validar(s: Estado) -> dict:
    fuente = Investigacion.model_validate(s["investigacion"])
    try:
        m = Metricas.model_validate(s["analisis"])
    except ValidationError:
        # Un análisis incompleto o mal formado no debe romper el grafo: se pide recalcular.
        return {"correccion": "recalcular", "motivo": "El análisis está incompleto o mal formado."}
    pedidos = fuente.validos
    if len(set(m.ids)) != len(m.ids) or m.ids != [p.id for p in pedidos] or m.total != fuente.total:
        return {"correccion": "recalcular", "motivo": "El total o los pedidos no coinciden con SQLite."}
    porcentaje = dos_decimales(100 * pedidos[0].total, fuente.total) if pedidos else None
    if m.promedio != dos_decimales(fuente.total, len(pedidos)) or m.porcentaje != porcentaje:
        return {"correccion": "recalcular", "motivo": "El promedio o el porcentaje no coincide."}
    if s["consulta"]["producto"] and pedidos:
        detalle_total = sum(i.cantidad * i.precio_unitario for i in fuente.items)
        if not fuente.items or fuente.detalle_id != pedidos[0].id or detalle_total != pedidos[0].total:
            return {"correccion": "detalle", "motivo": "Falta verificar el detalle del último pedido."}
        mayor = max(fuente.items, key=lambda i: i.precio_unitario)
        if (m.producto, m.precio) != (mayor.producto, mayor.precio_unitario):
            return {"correccion": "recalcular", "motivo": "Revisar el mayor precio unitario."}
    return {"validado": True, "correccion": "", "motivo": "Pedidos e importes verificados."}


def numero(n: float) -> str:
    """Formato argentino: 14500 -> '14.500,00'."""
    texto = f"{n:,.2f}"                      # '14,500.00'
    texto = texto.replace(",", "#")          # '14#500.00'
    texto = texto.replace(".", ",")          # '14#500,00'
    return texto.replace("#", ".")           # '14.500,00'


def informe(s: Estado) -> str:
    """Texto del informe validado. Solo contiene cifras que pasaron la validación."""
    datos = Investigacion.model_validate(s["investigacion"])
    m = Metricas.model_validate(s["analisis"])
    if not m.ids:
        respuesta = f"{datos.cliente} no tiene pedidos válidos. No hay promedio ni porcentaje."
    else:
        respuesta = (f"{datos.cliente} · Pedidos válidos: {len(m.ids)}. Total: ${numero(m.total)}. "
                     f"Ticket promedio: ${numero(m.promedio)}. Último válido: #{m.ids[0]} "
                     f"por ${numero(datos.validos[0].total)}.")
        if m.porcentaje is not None:
            respuesta += f" Representa el {numero(m.porcentaje)} % del total."
        if m.producto:
            respuesta += f" Producto más caro de ese pedido: {m.producto} (${numero(m.precio)})."
    cancelados = len(datos.pedidos) - len(m.ids)
    if cancelados:
        respuesta += f" Pedidos cancelados excluidos: {cancelados}."
    return respuesta


async def cerrar(s: Estado) -> dict:
    if s.get("aprobado") is False:
        respuesta = "Informe rechazado por el revisor. No se publicaron los resultados."
    elif s["validado"]:
        respuesta = informe(s)
        if s["aclaracion"]:
            # El supervisor decidió que el informe no cubre toda la pregunta. Se informa igual lo validado.
            respuesta = f"{s['aclaracion']} Lo que sí puedo informar: {respuesta}"
    else:
        respuesta = s["aclaracion"] or "No pude validar los datos."
    resultado = {"respuesta": respuesta, "messages": [AIMessage(content=respuesta)],
                 "motivo": "Respuesta preparada."}
    if s["validado"] and s.get("aprobado") is not False:
        resultado["anterior"] = s["investigacion"]["cliente_id"]
    else:
        resultado["anterior"] = None
    return resultado
