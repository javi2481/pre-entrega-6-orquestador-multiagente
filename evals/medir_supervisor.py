"""Mide cuántas veces el supervisor elige cada ruta en el primer paso, con el LLM real.

Uso, desde la raíz del repo:  python evals/medir_supervisor.py [repeticiones]
Requiere OPENAI_API_KEY y OPENAI_MODEL en .env. Cada repetición es una llamada al modelo
(6 preguntas x 10 repeticiones = 60 llamadas cortas, unos centavos con gpt-4o-mini).

Se espera "investigador" en las preguntas válidas y "aclarar" en las ajenas a la tienda.
Solo se llama al router del supervisor: no se consulta SQLite ni se ejecuta el grafo.
"""
import asyncio
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

from graph import entrada, estructurado  # noqa: E402
from llm import build_model  # noqa: E402
from state import Decision  # noqa: E402
import supervisor  # noqa: E402

VALIDAS = ["Informe de Ana López",
           "¿Cuál fue el producto más caro del último pedido de Ana López?",
           "¿Cuánto gastó el cliente 102?",
           "Ticket promedio de Carlos García"]
AJENAS = ["Hola, ¿qué tiempo hace hoy?",
          "Escribime un poema sobre el mar"]


async def medir(router, pregunta: str, repeticiones: int) -> Counter:
    estado = {**entrada(pregunta), "anterior": None}
    permitidas = supervisor.rutas_permitidas(estado)
    mensajes = [("system", supervisor.PROMPT),
                ("human", str(supervisor.situacion(estado, permitidas)))]
    decisiones = await asyncio.gather(*[router.ainvoke(mensajes) for _ in range(repeticiones)])
    return Counter(d.siguiente for d in decisiones)


async def main(repeticiones: int):
    router = estructurado(build_model("openai"), Decision)
    errores = 0
    for pregunta in VALIDAS + AJENAS:
        esperada = "investigador" if pregunta in VALIDAS else "aclarar"
        votos = await medir(router, pregunta, repeticiones)
        errores += repeticiones - votos[esperada]
        print(f"{votos[esperada]:>2}/{repeticiones} {esperada:<12} {dict(votos)}  {pregunta}")
    total = repeticiones * (len(VALIDAS) + len(AJENAS))
    print(f"\nDecisiones correctas: {total - errores}/{total}")


if __name__ == "__main__":
    load_dotenv(".env")
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 10))
