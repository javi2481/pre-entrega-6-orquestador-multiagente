"""Interfaz de consola con memoria SQLite persistente."""
import argparse
import asyncio
import os
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError
from graph import construir, entrada, config, modelo_configurado
import seed_db


async def ejecutar(pregunta: str, hilo: str, modo: str) -> int:
    """Muestra cada paso. Devuelve el código de salida: 0 si funcionó, 1 si falló algún nodo."""
    codigo = 0
    if not seed_db.DB_PATH.exists():
        seed_db.create_database(seed_db.DB_PATH)
    async with AsyncSqliteSaver.from_conn_string(os.getenv("MEMORIA_DB", "checkpoints.db")) as db:
        app = construir(modelo_configurado(modo), db)
        print(f"Modo: {modo} · Hilo: {hilo}")
        async for paso in app.astream(entrada(pregunta), config(hilo), stream_mode="updates"):
            for nodo, cambio in paso.items():
                print(f"{nodo:15} {cambio.get('motivo') or cambio.get('aclaracion', '')}")
                if (cambio.get("motivo") or "").startswith("Falló "):  # ver resultado_de_error
                    codigo = 1
                if cambio.get("respuesta"):
                    print(cambio["respuesta"])
    return codigo


if __name__ == "__main__":
    load_dotenv()
    parser = argparse.ArgumentParser(description="Informe de compras de un cliente")
    parser.add_argument("pregunta")
    parser.add_argument("--thread", default="demo")
    parser.add_argument("--modo", choices=["local", "openai", "anthropic"],
                        default=os.getenv("LLM_PROVIDER", "local"))
    args = parser.parse_args()
    try:
        raise SystemExit(asyncio.run(ejecutar(args.pregunta, args.thread, args.modo)))
    except GraphRecursionError:
        raise SystemExit("Se alcanzó el límite. El próximo turno se inicia limpio.")
    except ValueError as exc:
        raise SystemExit(str(exc))
