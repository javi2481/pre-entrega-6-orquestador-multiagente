"""Operaciones en pesos. Se redondea solo al presentar el resultado."""
from decimal import Decimal, ROUND_HALF_UP
from langchain_core.tools import tool
from state import Investigacion, Metricas


def dos_decimales(numerador: int, divisor: int) -> float | None:
    if not divisor:
        return None
    return float((Decimal(numerador) / divisor).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


@tool
def calcular_metricas(datos: dict) -> dict:
    """Calcula cantidad, total, promedio y peso del último pedido no cancelado."""
    investigacion = Investigacion.model_validate(datos)
    pedidos = investigacion.validos
    total = sum(p.total for p in pedidos)
    metricas = Metricas(ids=[p.id for p in pedidos], total=total,
                        promedio=dos_decimales(total, len(pedidos)),
                        porcentaje=dos_decimales(100 * pedidos[0].total, total) if pedidos else None)
    if investigacion.items:
        mayor = max(investigacion.items, key=lambda i: i.precio_unitario)
        metricas.producto = mayor.producto
        metricas.precio = mayor.precio_unitario
    return metricas.model_dump()
