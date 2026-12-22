"""Cada especialista devuelve únicamente el campo que le corresponde."""
from typing import Annotated, Literal
from langgraph.graph import MessagesState
from pydantic import BaseModel, ConfigDict, Field

Ruta = Literal["investigador", "analista", "validar", "aclarar", "finalizar"]


def acumular(actual: list | None, nuevo: list | None) -> list:
    """Reducer: agrega las entradas de cada nodo. Recibir None reinicia el registro del turno."""
    if nuevo is None:
        return []
    return (actual or []) + nuevo


class Contrato(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Decision(Contrato):
    """Decisión del supervisor: la ruta elegida y una frase que la justifica."""
    siguiente: Ruta
    razon: str


class Consulta(Contrato):
    """Nombre o ID explícito del cliente. Si es una continuación se usa el ID anterior."""
    nombre: str | None
    cliente_id: int | None
    continuacion: bool
    producto: bool  # ¿Consultar también el producto más caro del último pedido válido?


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
    contribuciones: Annotated[list[dict], acumular]
