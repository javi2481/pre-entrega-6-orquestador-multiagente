import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from agents.analyst_agent import analizar
from graph import construir, config, entrada
from state import Consulta, Decision
from tools.analysis import dos_decimales

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("pregunta,total,media,porcentaje,ids", [
    ("Informe de Ana López", 14500, 4833.33, 48.28, [1003, 1005, 1002]),
    ("Carlos García", 140000, 70000, 67.86, [1004, 1007]),
    ("cliente 104", 30000, 30000, 100, [1006]),
    ("Lucía Fernández", 0, None, None, []),
    ("Cliente 101", 7600, 7600, 100, [1001]),
])
async def test_metricas(pregunta, total, media, porcentaje, ids):
    r = await construir().ainvoke(entrada(pregunta))
    assert r["validado"]
    m = r["analisis"]
    assert (m["total"], m["promedio"], m["porcentaje"], m["ids"]) == (total, media, porcentaje, ids)


@pytest.mark.parametrize("pregunta,esperado", [
    ("García", "Marta García"), ("cliente 999", "no existe"),
    ("Ana López cliente 103", "no coinciden"), ("Hola", "nombre o el ID"),
    ("¿Y el promedio?", "nombre o el ID"),
])
async def test_pedir_aclaracion(pregunta, esperado):
    r = await construir().ainvoke(entrada(pregunta))
    assert esperado in r["respuesta"]
    assert not r["analisis"] and not r["validado"]


async def test_necesita_detalle():
    pasos = [p async for p in construir().astream(
        entrada("Producto más caro del último pedido de Ana López"), stream_mode="updates")]
    assert [next(iter(p)) for p in pasos] == [
        "supervisor", "investigador", "supervisor", "analista", "supervisor",
        "investigador", "supervisor", "analista", "supervisor", "validar", "supervisor", "sintesis"]
    assert "Teclado mecánico" in pasos[-1]["sintesis"]["respuesta"]


async def test_corrige_error_del_analista():
    async def fallo_unico(s, planificador=None):
        salida = await analizar(s)
        if not s["correccion"]:
            salida["analisis"]["total"] += 15000
        return salida
    r = await construir(analista=fallo_unico).ainvoke(entrada("Carlos García"))
    assert r["pasos"] == 6 and r["analisis"]["total"] == 140000 and r["validado"]


async def test_corta_si_el_error_persiste():
    async def fallo(s, planificador=None):
        salida = await analizar(s)
        salida["analisis"]["total"] = 1
        return salida
    r = await construir(analista=fallo).ainvoke(entrada("Ana López"))
    assert not r["validado"] and "No pude verificar" in r["respuesta"]


async def test_no_mezcla_clientes():
    app = construir(memoria=InMemorySaver())
    await app.ainvoke(entrada("Carlos García"), config("x"))
    assert "Carlos García" in (await app.ainvoke(entrada("¿Y su último pedido?"), config("x")))["respuesta"]
    assert not (await app.ainvoke(entrada("¿Y su último pedido?"), config("y")))["validado"]


async def test_recuperar_tras_corte():
    app = construir(memoria=InMemorySaver())
    with pytest.raises(GraphRecursionError):
        await app.ainvoke(entrada("Ana"), {**config("x"), "recursion_limit": 2})
    r = await app.ainvoke(entrada("Carlos"), config("x"))
    assert r["validado"] and r["analisis"]["total"] == 140000
    assert [m.type for m in r["messages"]] == ["human", "ai"]


async def test_modelo_estructurado_no_puede_saltar_validacion():
    class Simulado:
        def with_structured_output(self, esquema):
            def responder(mensajes):
                if esquema is Decision:
                    return Decision(siguiente="finalizar", razon="prueba")
                if esquema is Consulta:
                    return Consulta(cliente_id=102, nombre=None, continuacion=False, producto=False)
                return esquema(operacion="resumen")
            return RunnableLambda(responder)

        def bind_tools(self, herramientas):
            return RunnableLambda(lambda m: turno_de_guion([("buscar_pedidos", {"cliente_id": 102})], m))
    r = await construir(Simulado()).ainvoke(entrada("cliente 102"))
    assert r["pasos"] == 4 and r["validado"]


async def test_procesos_independientes(tmp_path):
    env = {**os.environ, "MEMORIA_DB": str(tmp_path / "hilo.db"),
           "TIENDA_DB": str(tmp_path / "tienda.db"), "PYTHONUTF8": "1"}
    def consultar(pregunta):
        return subprocess.check_output([sys.executable, "main.py", pregunta, "--modo", "local",
                                        "--thread", "persistencia"], cwd=Path(__file__).parents[1],
                                       env=env, encoding="utf-8")
    assert "Ana López" in consultar("Cliente 102")
    assert "Teclado" in consultar("¿Y el producto más caro del último pedido?")


async def test_analisis_incompleto_se_corrige():
    async def incompleto_una_vez(s, planificador=None):
        salida = await analizar(s)
        if not s["correccion"]:
            del salida["analisis"]["porcentaje"]
        return salida
    r = await construir(analista=incompleto_una_vez).ainvoke(entrada("Ana López"))
    assert r["validado"] and r["analisis"]["porcentaje"] == 48.28


async def test_analisis_incompleto_persistente_corta():
    async def incompleto(s, planificador=None):
        salida = await analizar(s)
        del salida["analisis"]["porcentaje"]
        return salida
    r = await construir(analista=incompleto).ainvoke(entrada("Ana López"))
    assert not r["validado"] and "No pude verificar" in r["respuesta"]


@pytest.mark.parametrize("pregunta,motivo", [
    ("¿Cuánto gastó Ana López en octubre?", "período"),
    ("¿Cuánto gastó Ana López hoy?", "período"),
    ("¿Cuánto gastó Ana López el día de hoy?", "período"),
    ("¿Cuánto gastó Ana López desde la Navidad pasada?", "período"),
    ("¿Cuánto gastó Ana López en los últimos 30 días?", "período"),
    ("Comparame lo que gastó Ana López con Carlos García", "comparación"),
    ("¿Cuál es el producto más barato del último pedido de Ana López?", "más barato"),
    ("cliente 102 y cliente 103", "más de un cliente"),
    ("¿Qué compró Ana López en el pedido 1002?", "pedido puntual"),
    ("¿Cuánto gastó Juan Pérez incluyendo cancelados?", "cancelados"),
])
async def test_avisa_si_esta_fuera_de_alcance(pregunta, motivo):
    r = await construir().ainvoke(entrada(pregunta))
    assert motivo in r["respuesta"] and not r["analisis"] and not r["validado"]


@pytest.mark.parametrize("pregunta", [
    "¿Cuánto gastó Ana López hasta hoy?",
    "¿Cuánto gastó Ana López hasta el día de hoy?",
    "Buenos días, informe de Ana López",
    "Informe de Ana López. Desde ya, gracias",
])
async def test_no_confunde_con_un_periodo(pregunta):
    r = await construir().ainvoke(entrada(pregunta))
    assert r["validado"] and r["analisis"]["total"] == 14500


async def test_contribuciones_registran_quien_aporto_que():
    r = await construir().ainvoke(entrada("Informe de Ana López"))
    agentes = [c["agente"] for c in r["contribuciones"]]
    assert agentes == ["supervisor", "investigador", "supervisor", "analista", "supervisor",
                       "validar", "supervisor", "sintesis"]
    por_agente = {c["agente"]: c["aporte"] for c in r["contribuciones"] if c["agente"] != "supervisor"}
    assert "3 pedidos para Ana López" in por_agente["investigador"]
    assert "Respuesta final" in por_agente["sintesis"]


async def test_contribuciones_se_reinician_en_cada_turno():
    app = construir(memoria=InMemorySaver())
    await app.ainvoke(entrada("Carlos García"), config("c"))
    r = await app.ainvoke(entrada("cliente 999"), config("c"))
    assert [c["agente"] for c in r["contribuciones"]] == ["supervisor", "investigador", "supervisor", "sintesis"]


def turno_de_guion(guion, mensajes):
    """SIMULACIÓN de tool calling: en cada turno pide la herramienta que sigue en el guion."""
    turno = sum(isinstance(m, AIMessage) for m in mensajes)
    if turno >= len(guion):
        return AIMessage(content="Listo.")
    nombre, argumentos = guion[turno]
    return AIMessage(content="", tool_calls=[{"name": nombre, "args": argumentos, "id": f"llamada-{turno}"}])


class LLMFalso:
    """SIMULACIÓN de un LLM, solo para tests. `elige(situacion)` decide la ruta del supervisor
    y `guion` es la secuencia de herramientas que pide el investigador."""

    def __init__(self, elige, producto=False, guion=None):
        self.elige = elige
        self.producto = producto
        self.guion = guion if guion is not None else [("buscar_pedidos", {"cliente_id": 102})]

    def with_structured_output(self, esquema):
        return RunnableLambda(lambda mensajes: self.responder(esquema, mensajes))

    def bind_tools(self, herramientas):
        return RunnableLambda(lambda mensajes: turno_de_guion(self.guion, mensajes))

    def responder(self, esquema, mensajes):
        if esquema is Decision:
            # El supervisor manda la situación como un diccionario escrito en texto.
            situacion = ast.literal_eval(mensajes[1][1])
            ruta, razon = self.elige(situacion)
            return Decision(siguiente=ruta, razon=razon)
        if esquema is Consulta:
            return Consulta(cliente_id=102, nombre=None, continuacion=False, producto=self.producto)
        if self.producto:
            return esquema(operacion="pedir_detalle")
        return esquema(operacion="resumen")


def modelo_que_decide(elige, producto=False):
    return LLMFalso(elige, producto)


async def nodos_de(pregunta, modelo):
    return [next(iter(p)) async for p in construir(modelo).astream(entrada(pregunta), stream_mode="updates")]


async def test_el_llm_decide_al_inicio_y_al_cierre():
    consultas = []
    def elige(s):
        consultas.append(s["rutas_permitidas"])
        return s["rutas_permitidas"][0], "ok"
    await construir(modelo_que_decide(elige)).ainvoke(entrada("cliente 102"))
    # En los pasos intermedios no hay una decisión real: calcular y validar los fija el código.
    assert consultas == [["investigador", "aclarar"], ["finalizar", "aclarar", "investigador"]]


async def test_el_llm_aclara_antes_de_investigar_sin_consultar_la_base():
    razon = "Preguntá por las compras de un cliente de la tienda."
    def elige(s):
        return ("aclarar", razon) if not s["cliente_identificado"] else (s["rutas_permitidas"][0], "ok")
    modelo = modelo_que_decide(elige)
    assert await nodos_de("¿Qué tiempo hace hoy?", modelo) == ["supervisor", "sintesis"]
    r = await construir(modelo).ainvoke(entrada("¿Qué tiempo hace hoy?"))
    assert r["respuesta"] == razon and not r["investigacion"]


async def test_las_correcciones_de_la_validacion_no_se_consultan_al_llm():
    async def fallo_unico(s, planificador=None):
        salida = await analizar(s)
        if not s["correccion"]:
            salida["analisis"]["total"] += 15000
        return salida
    consultas = []
    def elige(s):
        consultas.append(s["rutas_permitidas"])
        return s["rutas_permitidas"][0], "ok"
    r = await construir(modelo_que_decide(elige), analista=fallo_unico).ainvoke(entrada("cliente 102"))
    # La validación pidió recalcular: ese paso lo decide el código, sin consultar al LLM.
    assert r["validado"] and r["pasos"] == 6
    assert consultas == [["investigador", "aclarar"], ["finalizar", "aclarar", "investigador"]]


async def test_el_llm_decide_aclarar_aunque_el_informe_este_validado():
    razon = "El informe no incluye el email del cliente."
    r = await construir(modelo_que_decide(lambda s: ("aclarar", razon) if s["informe_validado"]
                                          else (s["rutas_permitidas"][0], "ok"))
                        ).ainvoke(entrada("cliente 102"))
    # Se avisa lo que falta y se informa igual lo validado: un aclarar de más no pierde datos.
    assert r["respuesta"].startswith(razon) and "Total: $14.500,00" in r["respuesta"] and r["validado"]


async def test_el_llm_pide_refinar_con_el_detalle_tras_validar():
    def elige(s):
        if s["informe_validado"] and "investigador" in s["rutas_permitidas"]:
            return "investigador", "El usuario pidió un artículo y falta el detalle."
        return s["rutas_permitidas"][0], "ok"
    modelo = modelo_que_decide(elige)
    nodos = await nodos_de("cliente 102", modelo)
    assert nodos.count("investigador") == 2 and nodos[-1] == "sintesis"
    r = await construir(modelo).ainvoke(entrada("cliente 102"))
    assert r["validado"] and r["analisis"]["producto"] == "Teclado mecánico"


async def test_el_llm_adelanta_el_detalle_y_evita_un_paso_del_analista():
    def elige(s):
        if not s["informe_validado"] and "investigador" in s["rutas_permitidas"]:
            return "investigador", "Necesito los artículos antes de calcular."
        return s["rutas_permitidas"][0], "ok"
    nodos = await nodos_de("producto más caro del cliente 102", modelo_que_decide(elige, producto=True))
    # En modo local son 12 nodos porque el analista tiene que pedir el detalle. Acá el LLM lo adelanta.
    assert nodos == ["supervisor", "investigador", "supervisor", "investigador", "supervisor",
                     "analista", "supervisor", "validar", "supervisor", "sintesis"]


async def test_una_ruta_no_permitida_del_llm_se_descarta():
    modelo = modelo_que_decide(lambda s: ("finalizar", "quiero terminar ya"), producto=True)
    r = await construir(modelo).ainvoke(entrada("producto más caro del cliente 102"))
    assert r["validado"] and r["analisis"]["producto"] == "Teclado mecánico"
    assert any("Se descartó finalizar" in c["aporte"] for c in r["contribuciones"])


async def test_productos_genericos_no_activan_el_producto_mas_caro():
    r = await construir().ainvoke(entrada("¿Cuánto gastó Ana López en productos electrónicos?"))
    assert r["validado"] and r["analisis"]["producto"] is None


@pytest.mark.parametrize("pregunta", ["cliente 999", "Pedro Gómez cliente 3"])
async def test_el_error_de_la_herramienta_no_llega_al_usuario(pregunta):
    r = await construir().ainvoke(entrada(pregunta))
    assert "buscar_cliente" not in r["respuesta"] and "Error:" not in r["respuesta"]


async def test_divisor_cero():
    assert dos_decimales(0, 0) is None


async def test_demo_ambiguedad(capsys):
    from demo import mostrar
    eventos = await mostrar("¿Cuánto pidió García?")
    assert "analista" not in eventos
    assert "Marta García" in capsys.readouterr().out


# ---------- Errores que no se resuelven reintentando ----------

async def test_si_falla_sqlite_el_usuario_recibe_un_mensaje_claro(monkeypatch):
    import sqlite3
    import tools.research

    def sin_base(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(tools.research, "conectar", sin_base)

    r = await construir().ainvoke(entrada("Informe de Ana López"))
    assert "base de datos" in r["respuesta"]
    assert "locked" not in r["respuesta"]
    assert not r["validado"] and r["anterior"] is None


class LLMCaido:
    """SIMULACIÓN de un proveedor que rechaza la clave: el error no se arregla reintentando."""

    def with_structured_output(self, esquema):
        def falla(mensajes):
            import httpx
            import openai
            respuesta = httpx.Response(401, request=httpx.Request("POST", "https://api.openai.com"))
            raise openai.AuthenticationError("Incorrect API key", response=respuesta, body=None)
        return RunnableLambda(falla)

    def bind_tools(self, herramientas):
        return self.with_structured_output(None)


async def test_si_el_llm_sigue_fallando_el_usuario_recibe_un_mensaje_claro():
    r = await construir(LLMCaido()).ainvoke(entrada("cliente 102"))
    assert "modelo de lenguaje" in r["respuesta"]
    assert "API key" not in r["respuesta"]
    assert "minutos" not in r["respuesta"]  # una clave rechazada no se arregla esperando
    assert not r["validado"]


@pytest.mark.parametrize("modelo,codigo", [(None, 0), (LLMCaido(), 1)])
async def test_el_codigo_de_salida_indica_si_fallo(modelo, codigo, tmp_path, monkeypatch):
    import main
    monkeypatch.setenv("MEMORIA_DB", str(tmp_path / "hilo.db"))
    monkeypatch.setattr(main, "modelo_configurado", lambda modo: modelo)
    assert await main.ejecutar("cliente 102", "hilo", "local") == codigo


async def test_si_falla_la_sintesis_igual_hay_respuesta(monkeypatch):
    import validation

    def roto(s):
        raise KeyError("cliente")
    monkeypatch.setattr(validation, "informe", roto)

    r = await construir().ainvoke(entrada("Informe de Ana López"))
    assert r["respuesta"].startswith("No pude completar")
    assert r["contribuciones"][-1]["agente"] == "sintesis"


# ---------- Alcance: lo decide el código, con y sin LLM ----------

class LLMQueInterpreta(LLMFalso):
    """SIMULACIÓN: el extractor devuelve la consulta indicada y el supervisor finaliza."""

    def __init__(self, consulta):
        guion = [("buscar_cliente", {"nombre": consulta.nombre}), ("buscar_pedidos", {"cliente_id": 102})]
        super().__init__(lambda s: (s["rutas_permitidas"][0], "ok"), guion=guion)
        self.consulta = consulta

    def responder(self, esquema, mensajes):
        if esquema is Consulta:
            return self.consulta
        return super().responder(esquema, mensajes)


def consulta_de(nombre):
    return Consulta(nombre=nombre, cliente_id=None, continuacion=False, producto=False)


async def test_con_llm_al_dia_de_hoy_no_se_rechaza_como_periodo():
    modelo = LLMQueInterpreta(consulta_de("Ana López"))
    r = await construir(modelo).ainvoke(entrada("Informe de Ana López al día de hoy"))
    assert r["validado"] and r["analisis"]["total"] == 14500


async def test_sin_llm_al_dia_de_hoy_no_se_rechaza_como_periodo():
    r = await construir().ainvoke(entrada("Informe de Ana López al día de hoy"))
    assert r["validado"] and r["analisis"]["total"] == 14500


async def test_con_llm_el_alcance_lo_decide_el_codigo():
    # El modelo no marca el período: el límite lo ponen las palabras clave.
    modelo = LLMQueInterpreta(consulta_de("Ana López"))
    r = await construir(modelo).ainvoke(entrada("¿Cuánto gastó Ana López en marzo?"))
    assert "período" in r["respuesta"] and not r["analisis"] and not r["validado"]


async def test_el_supervisor_le_indica_al_llm_la_etapa_del_flujo():
    etapas = []
    def elige(s):
        etapas.append(s["etapa"])
        if s["etapa"] == "calculo":
            return "investigador", "Necesito los artículos antes de calcular."
        return s["rutas_permitidas"][0], "ok"
    await construir(modelo_que_decide(elige, producto=True)).ainvoke(entrada("producto más caro del cliente 102"))
    assert etapas == ["inicio", "calculo", "cierre"]


# ---------- Tool calling: el investigador elige las herramientas ----------

def investigador_con_guion(guion):
    return LLMFalso(lambda s: (s["rutas_permitidas"][0], "ok"), guion=guion)


async def test_con_llm_el_investigador_elige_las_herramientas():
    modelo = investigador_con_guion([("buscar_cliente", {"nombre": "Ana López"}),
                                     ("buscar_pedidos", {"cliente_id": 102})])
    r = await construir(modelo).ainvoke(entrada("Informe de Ana López"))
    assert r["validado"] and r["analisis"]["total"] == 14500
    aporte = next(c["aporte"] for c in r["contribuciones"] if c["agente"] == "investigador")
    assert "buscar_cliente → buscar_pedidos" in aporte


@pytest.mark.parametrize("pregunta,guion,esperado", [
    # El modelo inventa un ID que no salió de ninguna herramienta ni de la pregunta.
    ("Informe de Ana López", [("buscar_pedidos", {"cliente_id": 103})], "confirmar el cliente"),
    # El modelo inventa un nombre que el usuario no escribió.
    ("Informe del cliente", [("buscar_cliente", {"nombre": "Juan Pérez"}),
                             ("buscar_pedidos", {"cliente_id": 101})], "confirmar el cliente"),
    # Apellido ambiguo: el modelo elige uno igual.
    ("¿Cuánto gastó García?", [("buscar_cliente", {"nombre": "García"}),
                               ("buscar_pedidos", {"cliente_id": 103})], "Carlos García o Marta García"),
    # El nombre y el ID de la pregunta son de clientes distintos.
    ("Ana López cliente 103", [("buscar_cliente", {"nombre": "Ana López"}),
                               ("buscar_pedidos", {"cliente_id": 103})], "no coinciden"),
    # El ID no existe: la respuesta no muestra el texto de la herramienta.
    ("cliente 999", [("buscar_pedidos", {"cliente_id": 999})], "no existe"),
    # El modelo no llega a pedir los pedidos.
    ("Hola", [], "nombre o el ID"),
])
async def test_con_llm_los_guardrails_revisan_las_herramientas(pregunta, guion, esperado):
    r = await construir(investigador_con_guion(guion)).ainvoke(entrada(pregunta))
    assert esperado in r["respuesta"]
    assert not r["investigacion"] and not r["validado"] and "Error:" not in r["respuesta"]


async def test_con_llm_el_bucle_de_herramientas_tiene_limite():
    guion = [("buscar_cliente", {"nombre": "Ana López"})] * 20
    r = await construir(investigador_con_guion(guion)).ainvoke(entrada("Informe de Ana López"))
    assert not r["investigacion"] and "nombre o el ID" in r["respuesta"]
