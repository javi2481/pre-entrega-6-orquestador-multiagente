"""Muestra en orden los eventos reales que produjo el grafo."""
from graph import construir, entrada, config


async def mostrar(pregunta, modelo=None):
    print(pregunta)
    eventos = []
    async for paso in construir(modelo).astream(entrada(pregunta), config("demo"), stream_mode="updates"):
        for nodo, salida in paso.items():
            eventos.append(nodo)
            motivo = salida.get("motivo") or salida.get("aclaracion", "")
            print(f"{len(eventos):02d}  {nodo:<15} {motivo}")
            if salida.get("respuesta"):
                print("\n" + salida["respuesta"])
    return eventos
