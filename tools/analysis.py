"""Operaciones en pesos. Se redondea a dos decimales al calcular el resultado."""
from langchain_core.tools import tool
from state import Investigacion, Metricas


def dos_decimales(numerador: int, divisor: int) -> float | None:
    """Divide y redondea a dos decimales. Si el divisor es 0 devuelve None."""
    if divisor == 0:
        return None
    return round(numerador / divisor, 2)


@tool
def calcular_metricas(datos: dict) -> dict:
    """Calcula cantidad, total, promedio y peso del último pedido no cancelado."""
    investigacion = Investigacion.model_validate(datos)
    pedidos = investigacion.validos
    total = sum(p.total for p in pedidos)

    promedio = dos_decimales(total, len(pedidos))
    porcentaje = None
    if pedidos:
        porcentaje = dos_decimales(100 * pedidos[0].total, total)

    metricas = Metricas(ids=[p.id for p in pedidos], total=total,
                        promedio=promedio, porcentaje=porcentaje)
    if investigacion.items:
        mayor = max(investigacion.items, key=lambda i: i.precio_unitario)
        metricas.producto = mayor.producto
        metricas.precio = mayor.precio_unitario
    return metricas.model_dump()
