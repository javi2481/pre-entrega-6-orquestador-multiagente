"""Cada especialista devuelve únicamente el campo que le corresponde."""
from typing import Literal
from langgraph.graph import MessagesState
from pydantic import BaseModel, ConfigDict, Field

# Los nombres de las rutas que puede elegir el supervisor.
Ruta = Literal["investigador", "analista", "validar", "aclarar", "finalizar"]


class Contrato(BaseModel):
    """Base de todos los modelos. Con extra="forbid", si llega un campo que no está definido, da error."""
    model_config = ConfigDict(extra="forbid")


class Decision(Contrato):
    """Decisión del supervisor: la ruta elegida y una frase que la justifica."""
    siguiente: Ruta
    razon: str


# Pedidos que el informe todavía no resuelve.
Alcance = Literal["periodo", "comparacion", "varios_clientes", "ranking", "mas_barato",
                  "pedido_puntual", "incluir_cancelados"]


class Consulta(Contrato):
    """Nombre o ID explícito del cliente. Si es una continuación se usa el ID anterior."""
    nombre: str | None
    cliente_id: int | None
    continuacion: bool
    producto: bool  # ¿Consultar también el producto más caro del último pedido válido?
    # Sin valor por defecto, como los demás: la salida estructurada estricta pide todos los campos.
    fuera_de_alcance: Alcance | None


class Pedido(Contrato):
    id: int
    fecha: str
    estado: str
    total: int = Field(ge=0)


class Item(Contrato):
    producto: str
    cantidad: int = Field(gt=0)
    precio_unitario: int = Field(ge=0)


class Investigacion(Contrato):
    cliente_id: int
    cliente: str
    pedidos: list[Pedido]
    total: int = Field(ge=0)
    detalle_id: int | None = None
    items: list[Item] = Field(default_factory=list)

    @property
    def validos(self):
        return sorted((p for p in self.pedidos if p.estado != "cancelado"),
                      key=lambda p: (p.fecha, p.id), reverse=True)


class Metricas(Contrato):
    ids: list[int]
    total: int = Field(ge=0)
    promedio: float | None
    porcentaje: float | None
    producto: str | None = None
    precio: int | None = None


class Estado(MessagesState, total=False):
    pregunta: str
    anterior: int | None
    consulta: dict | None
    investigacion: dict | None
    analisis: dict | None
    aclaracion: str
    correccion: str
    siguiente: Ruta
    pasos: int
    motivo: str
    validado: bool
    respuesta: str
    aprobado: bool | None
    # Trazabilidad: una entrada {"agente", "paso", "aporte"} por cada intervención del turno.
    contribuciones: list[dict]
