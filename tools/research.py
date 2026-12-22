"""Herramientas del agente: consultas a la base de la tienda (data/tienda.db).

Cada tool devuelve JSON si encuentra datos, o un texto que empieza con "Error:" si no.
Un error de negocio se informa al supervisor. Un fallo de conexión se propaga.

El docstring de cada tool es lo que lee el LLM para decidir cuando usarla.
Son funciones normales: cuando el grafo async las ejecuta, LangChain las corre en
otro hilo, asi que no bloquean el event loop.
"""

import json
import sqlite3
import unicodedata

from langchain_core.tools import tool
from pydantic import BaseModel, Field

import seed_db


def conectar() -> sqlite3.Connection:
    """Abre la base en modo de solo lectura."""
    conn = sqlite3.connect(seed_db.DB_PATH.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row  # para leer las filas como diccionarios
    return conn


def sin_acentos(texto: str) -> str:
    """'Ana López' -> 'ana lopez', para buscar sin importar mayusculas ni acentos."""
    texto = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in texto if not unicodedata.combining(c)).lower()


class BuscarClienteInput(BaseModel):
    nombre: str = Field(description="Nombre o parte del nombre del cliente, por ejemplo 'Ana López' o 'García'.")


class BuscarPedidosInput(BaseModel):
    cliente_id: int = Field(description="Id numerico del cliente, por ejemplo 102. Si no lo sabes, usa buscar_cliente.")


class DetallePedidoInput(BaseModel):
    pedido_id: int = Field(description="Id numerico del pedido, por ejemplo 1003. Sale de buscar_pedidos.")


@tool(args_schema=BuscarClienteInput)
def buscar_cliente(nombre: str) -> str:
    """Busca clientes de la tienda por nombre y devuelve su id.

    Usala cuando el usuario nombra a un cliente pero no da su id: las otras herramientas
    necesitan el id. No distingue mayusculas ni acentos. Si devuelve varios clientes con
    un "aviso", no elijas uno al azar: pedile al usuario que aclare a cual se refiere.
    """
    conn = conectar()
    filas = conn.execute("SELECT id, nombre FROM clientes ORDER BY id").fetchall()
    conn.close()

    clientes = []
    for fila in filas:
        if sin_acentos(nombre) in sin_acentos(fila["nombre"]):
            clientes.append({"id": fila["id"], "nombre": fila["nombre"]})

    if not clientes:
        return f"Error: no hay clientes cuyo nombre contenga '{nombre}'. Pedile al usuario el nombre completo o el id."

    resultado = {"clientes": clientes}
    if len(clientes) > 1:
        resultado["aviso"] = f"Hay {len(clientes)} clientes que coinciden. Pedile al usuario que aclare cual."
    return json.dumps(resultado, ensure_ascii=False)


@tool(args_schema=BuscarPedidosInput)
def buscar_pedidos(cliente_id: int) -> str:
    """Devuelve el resumen de pedidos de un cliente: cantidad, total gastado en pesos y la
    lista de pedidos (id, fecha, estado y total), del mas reciente al mas antiguo.

    Usala para preguntas sobre cuantos pedidos hizo un cliente, cuanto gasto en total o
    cual fue su ultimo pedido (campo "ultimo_pedido_id"). El total NO suma los pedidos
    cancelados; si "cancelados" es mayor a 0, aclaraselo al usuario. No incluye los productos: para
    eso usa detalle_pedido con el id del pedido.
    """
    conn = conectar()
    cliente = conn.execute("SELECT nombre FROM clientes WHERE id = ?", (cliente_id,)).fetchone()
    if cliente is None:
        conn.close()
        return f"Error: el cliente {cliente_id} no existe. Si tenes el nombre, buscalo con buscar_cliente."

    filas = conn.execute(
        """
        SELECT pedidos.id, pedidos.fecha, pedidos.estado,
               SUM(items.cantidad * items.precio_unitario) AS total
        FROM pedidos JOIN items ON items.pedido_id = pedidos.id
        WHERE pedidos.cliente_id = ?
        GROUP BY pedidos.id
        ORDER BY pedidos.fecha DESC
        """,
        (cliente_id,),
    ).fetchall()
    conn.close()

    lista = [dict(fila) for fila in filas]
    no_cancelados = [pedido for pedido in lista if pedido["estado"] != "cancelado"]
    resultado = {
        "cliente_id": cliente_id,
        "cliente": cliente["nombre"],
        "pedidos": len(lista),
        "cancelados": len(lista) - len(no_cancelados),
        "total": sum(pedido["total"] for pedido in no_cancelados),
        "ultimo_pedido_id": lista[0]["id"] if lista else None,
        "lista": lista,
    }
    return json.dumps(resultado, ensure_ascii=False)


@tool(args_schema=DetallePedidoInput)
def detalle_pedido(pedido_id: int) -> str:
    """Devuelve el detalle de un pedido: fecha, estado, cliente, productos comprados con
    cantidad y precio unitario, y el total en pesos.

    Usala cuando el usuario pregunta que compro en un pedido, que productos tenia o en que
    estado esta. Necesita el id del pedido, que se obtiene con buscar_pedidos.
    """
    conn = conectar()
    pedido = conn.execute("SELECT id, cliente_id, fecha, estado FROM pedidos WHERE id = ?", (pedido_id,)).fetchone()
    if pedido is None:
        conn.close()
        return f"Error: el pedido {pedido_id} no existe. Usa buscar_pedidos para ver los ids del cliente."

    filas = conn.execute(
        "SELECT producto, cantidad, precio_unitario FROM items WHERE pedido_id = ?", (pedido_id,)
    ).fetchall()
    conn.close()

    items = [dict(fila) for fila in filas]
    resultado = dict(pedido)
    resultado["items"] = items
    resultado["total"] = sum(item["cantidad"] * item["precio_unitario"] for item in items)
    return json.dumps(resultado, ensure_ascii=False)


TOOLS = [buscar_cliente, buscar_pedidos, detalle_pedido]
