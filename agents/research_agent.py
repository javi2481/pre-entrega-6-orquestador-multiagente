"""Investigador. Busca al cliente y sus pedidos con las herramientas de lectura de SQLite."""
import json
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from state import Alcance, Consulta, Estado, Investigacion
from tools.research import buscar_cliente, buscar_pedidos, detalle_pedido, sin_acentos

PROMPT = """Sos el investigador de una tienda. Extraé nombre o identificador de cliente
solo si figura en la pregunta. No inventes IDs. Indicá continuacion si hace referencia
al cliente previo sin nombrarlo. Marcá producto si pide el producto más caro del
último pedido válido. No calcules importes ni decidas a qué nodo ir.

El informe solo cubre, para un cliente, todo su historial: total gastado, ticket promedio,
porcentaje del último pedido válido y su producto más caro. Completá fuera_de_alcance si la
pregunta pide otra cosa:
- periodo: un rango de fechas, un mes, un año o "desde/hasta" una fecha pasada.
- comparacion: comparar clientes entre sí.
- varios_clientes: más de un cliente.
- ranking: un ranking o todos los clientes.
- mas_barato: el producto más barato o el menor precio.
- pedido_puntual: un pedido que no es el último (por número u orden).
- incluir_cancelados: sumar los pedidos cancelados al total.
Referirse al presente ("al día de hoy", "hasta ahora", "actual") NO es un período: es el
informe normal. Si la pregunta se puede responder con el informe, dejá fuera_de_alcance en null."""

# Nombres que reconoce el modo local (los clientes de ejemplo). Los más largos van primero.
NOMBRES = ["ana lopez", "carlos garcia", "marta garcia", "juan perez", "lucia fernandez",
           "ana", "carlos", "marta", "juan", "lucia", "garcia", "perez", "lopez", "fernandez"]
NOMBRES_DE_PILA = ["ana", "carlos", "marta", "juan", "lucia"]

MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
         "septiembre", "setiembre", "octubre", "noviembre", "diciembre"]

SOPORTADO = ("Puedo informar, para un cliente: total gastado, ticket promedio, porcentaje del último "
             "pedido válido y su producto más caro.")


# ---------- Utilidades para leer la pregunta ----------

def separar_palabras(texto: str) -> list[str]:
    """'¿Cuánto gastó Ana López?' -> ['cuanto', 'gasto', 'ana', 'lopez']"""
    texto = sin_acentos(texto)
    for signo in "¿?¡!,.;:()#":
        texto = texto.replace(signo, " ")
    return texto.split()


def ids_mencionados(palabras: list[str]) -> list[int]:
    """Busca 'cliente 102' o 'id 102' y devuelve los números."""
    ids = []
    for i in range(len(palabras) - 1):
        if palabras[i] in ("cliente", "id") and palabras[i + 1].isdigit():
            ids.append(int(palabras[i + 1]))
    return ids


def buscar_nombre(palabras: list[str]) -> str | None:
    """Devuelve el primer nombre conocido que aparece en la pregunta."""
    frase = " " + " ".join(palabras) + " "
    for nombre in NOMBRES:
        if " " + nombre + " " in frase:
            return nombre
    return None


def pide_producto(palabras: list[str]) -> bool:
    """True si pregunta por el producto o artículo MÁS CARO. 'Productos electrónicos' no cuenta."""
    habla_de_producto = False
    for palabra in ("producto", "productos", "articulo", "articulos"):
        if palabra in palabras:
            habla_de_producto = True
    return habla_de_producto and "mas" in palabras and "caro" in palabras


def es_continuacion(palabras: list[str]) -> bool:
    """True si es una pregunta de seguimiento: '¿Y su último pedido?'"""
    if len(palabras) > 0 and palabras[0] == "y":
        return True
    frase = " ".join(palabras)
    for pista in ("mismo cliente", "ese cliente", "su ultima", "su ultimo"):
        if pista in frase:
            return True
    return False


def consulta_local(texto: str) -> Consulta:
    """Lee la pregunta sin LLM. Vocabulario limitado a los clientes de ejemplo."""
    palabras = separar_palabras(texto)
    ids = ids_mencionados(palabras)
    return Consulta(nombre=buscar_nombre(palabras),
                    cliente_id=ids[0] if ids else None,
                    continuacion=es_continuacion(palabras),
                    producto=pide_producto(palabras),
                    fuera_de_alcance=alcance_local(palabras))


# ---------- Consultas que el sistema todavía no resuelve ----------

def pide_periodo(palabras: list[str]) -> bool:
    periodos = MESES + ["mes", "meses", "semana", "semanas", "trimestre", "semestre",
                        "anio", "anios", "ano", "hoy", "ayer"]
    for palabra in palabras:
        if palabra in periodos:
            return True
        if len(palabra) == 4 and palabra.isdigit() and palabra.startswith("20"):  # un año: 2026
            return True
    return False


def pide_comparar(palabras: list[str]) -> bool:
    for palabra in palabras:
        if palabra.startswith("compar") or palabra in ("versus", "vs", "contra"):
            return True
    return "diferencia entre" in " ".join(palabras)


def menciona_varios_clientes(palabras: list[str]) -> bool:
    ids = set(ids_mencionados(palabras))
    nombres = set()
    for palabra in palabras:
        if palabra in NOMBRES_DE_PILA:
            nombres.add(palabra)
    return len(ids) >= 2 or len(nombres) >= 2


def pide_ranking(palabras: list[str]) -> bool:
    if "ranking" in palabras or "top" in palabras:
        return True
    frase = " ".join(palabras)
    for pista in ("todos los clientes", "cliente que mas", "clientes que mas"):
        if pista in frase:
            return True
    return False


def pide_mas_barato(palabras: list[str]) -> bool:
    for palabra in ("barato", "baratos", "minimo"):
        if palabra in palabras:
            return True
    frase = " ".join(palabras)
    return "menor precio" in frase or "menos caro" in frase


def pide_pedido_puntual(palabras: list[str]) -> bool:
    """'el pedido 1002' o 'el segundo pedido'."""
    ordinales = ("primer", "primero", "segundo", "tercer", "tercero")
    for i, palabra in enumerate(palabras):
        if palabra != "pedido":
            continue
        if i + 1 < len(palabras) and palabras[i + 1].isdigit():
            return True
        if i > 0 and palabras[i - 1] in ordinales:
            return True
    return False


def pide_incluir_cancelados(palabras: list[str]) -> bool:
    hay_cancelados = False
    pide_incluir = False
    for palabra in palabras:
        if palabra.startswith("cancelad"):
            hay_cancelados = True
        if palabra.startswith("incluy") or palabra == "sumando":
            pide_incluir = True
    frase = " ".join(palabras)
    if "con cancelados" in frase or "con los cancelados" in frase:
        pide_incluir = True
    return hay_cancelados and pide_incluir


def alcance_local(palabras: list[str]) -> Alcance | None:
    """Modo sin LLM: detecta por palabras clave lo que el sistema no resuelve. Si no, None."""
    if pide_periodo(palabras):
        return "periodo"
    if pide_comparar(palabras):
        return "comparacion"
    if menciona_varios_clientes(palabras):
        return "varios_clientes"
    if pide_ranking(palabras):
        return "ranking"
    if pide_mas_barato(palabras):
        return "mas_barato"
    if pide_pedido_puntual(palabras):
        return "pedido_puntual"
    if pide_incluir_cancelados(palabras):
        return "incluir_cancelados"
    return None


MOTIVOS = {"periodo": "un período de tiempo",
           "comparacion": "una comparación entre clientes",
           "varios_clientes": "más de un cliente",
           "ranking": "un ranking o todos los clientes",
           "mas_barato": "el producto más barato o el menor precio",
           "pedido_puntual": "un pedido puntual",
           "incluir_cancelados": "los pedidos cancelados en el total"}


def aviso_fuera_de_alcance(alcance: Alcance) -> str:
    return f"Tu consulta pide {MOTIVOS[alcance]}, que todavía no resuelvo. {SOPORTADO}"


# ---------- Pasos del investigador ----------

async def buscar_detalle(s: Estado) -> dict:
    """Trae los artículos del último pedido válido y los agrega a la investigación."""
    datos = Investigacion.model_validate(s["investigacion"])
    pedido = datos.validos[0]

    bruto = await detalle_pedido.ainvoke({"pedido_id": pedido.id})
    if bruto.startswith("Error:"):
        return {"aclaracion": f"No pude obtener el detalle del pedido {pedido.id}."}
    detalle = json.loads(bruto)
    if detalle["cliente_id"] != datos.cliente_id or detalle["id"] != pedido.id:
        return {"aclaracion": "El detalle no coincide con el cliente o pedido."}

    nuevos_datos = datos.model_dump()
    nuevos_datos["items"] = detalle["items"]
    nuevos_datos["detalle_id"] = detalle["id"]
    actualizado = Investigacion(**nuevos_datos)  # al crearlo, Pydantic valida los datos
    return {"investigacion": actualizado.model_dump(), "correccion": "",
            "motivo": f"Consulté los artículos del pedido {pedido.id}."}


async def identificar_cliente(s: Estado, q: Consulta) -> tuple[int | None, str | None]:
    """Devuelve (cliente_id, None) si lo identifica, o (None, mensaje) si hay que aclarar."""
    pregunta = s["pregunta"]
    cliente_id = q.cliente_id

    if cliente_id is not None and str(cliente_id) not in separar_palabras(pregunta):
        return None, "Necesito confirmar el identificador del cliente."

    if q.nombre:
        if sin_acentos(q.nombre) not in sin_acentos(pregunta):
            return None, "Necesito confirmar el nombre del cliente."
        bruto = await buscar_cliente.ainvoke({"nombre": q.nombre})
        if bruto.startswith("Error:"):
            return None, f"No encontré clientes con el nombre '{q.nombre}'. Indicá el nombre completo o el ID."
        opciones = json.loads(bruto)["clientes"]
        if cliente_id is not None:
            opciones = [c for c in opciones if c["id"] == cliente_id]
        if not opciones:
            return None, "El nombre y el ID no coinciden. ¿Cuál es el correcto?"
        if len(opciones) > 1:
            nombres = [c["nombre"] for c in opciones]
            return None, "¿A qué cliente te referís? " + " o ".join(nombres) + "."
        cliente_id = opciones[0]["id"]

    if cliente_id is None and q.continuacion:
        cliente_id = s.get("anterior")  # el cliente de la pregunta anterior, si lo hubo
    if cliente_id is None:
        return None, "Indicá el nombre o el ID de un cliente de la tienda."
    return cliente_id, None


def resultado_de_pedidos(q: Consulta, cliente_id: int, bruto: str, prefijo: str = "") -> dict:
    """Arma la investigación con el JSON que devolvió buscar_pedidos. Las cifras salen de SQLite."""
    if bruto.startswith("Error:"):
        return {"aclaracion": f"El cliente {cliente_id} no existe. Indicá el nombre o un ID válido."}
    r = json.loads(bruto)
    datos = Investigacion(cliente_id=cliente_id, cliente=r["cliente"],
                          pedidos=r["lista"], total=r["total"])
    return {"consulta": q.model_dump(), "investigacion": datos.model_dump(),
            "motivo": f"{prefijo}Encontré {len(datos.pedidos)} pedidos para {datos.cliente}."}


async def buscar_pedidos_del_cliente(q: Consulta, cliente_id: int) -> dict:
    bruto = await buscar_pedidos.ainvoke({"cliente_id": cliente_id})
    return resultado_de_pedidos(q, cliente_id, bruto)


# ---------- Con LLM: el modelo elige las herramientas y el código revisa la traza ----------

PROMPT_HERRAMIENTAS = """Sos el investigador de una tienda. Encontrá al cliente de la pregunta y
traé sus pedidos con buscar_pedidos.
- Si la pregunta da el id del cliente, usalo directamente con buscar_pedidos.
- Si da un nombre, buscalo primero con buscar_cliente y usá el id que devuelve.
- Si buscar_cliente devuelve varios clientes, no elijas uno: terminá sin llamar a buscar_pedidos.
- Si la pregunta no nombra a ningún cliente, terminá sin llamar a herramientas.
- No inventes nombres ni ids. No calcules importes.
- Llamá a buscar_pedidos una sola vez y terminá. Aunque la pregunta sea sobre productos o
  artículos, tu tarea termina ahí: el detalle de artículos lo consulta otro paso del sistema."""

HERRAMIENTAS = [buscar_cliente, buscar_pedidos]
MAX_TURNOS = 4  # turnos del modelo; corta un bucle de herramientas que no termina


async def usar_herramientas(agente, mensajes: list) -> list[tuple[str, dict, str]]:
    """Bucle de tool calling. Devuelve la traza: (herramienta, argumentos, resultado)."""
    por_nombre = {h.name: h for h in HERRAMIENTAS}
    traza = []
    for _ in range(MAX_TURNOS):
        respuesta = await agente.ainvoke(mensajes)
        mensajes.append(respuesta)
        if not respuesta.tool_calls:
            break
        for llamada in respuesta.tool_calls:
            herramienta = por_nombre.get(llamada["name"])
            if herramienta is None:
                resultado = f"Error: la herramienta {llamada['name']} no existe."
            else:
                resultado = await herramienta.ainvoke(llamada["args"])
            traza.append((llamada["name"], llamada["args"], resultado))
            mensajes.append(ToolMessage(resultado, tool_call_id=llamada["id"]))
    return traza


def revisar_traza(s: Estado, q: Consulta, traza: list[tuple[str, dict, str]]) -> dict:
    """Guardrails: solo se aceptan pedidos de un cliente respaldado por la pregunta o las herramientas.

    Respaldado = su ID está en la pregunta, es el de la pregunta anterior en una continuación,
    o lo devolvió buscar_cliente como único resultado para un nombre que el usuario escribió.
    Los mensajes al usuario los arma el código: nunca muestran el texto de una herramienta.
    """
    pregunta = s["pregunta"]
    ids_pregunta = set(ids_mencionados(separar_palabras(pregunta)))
    ids_por_nombre, ambiguos, no_encontrado = set(), None, None
    for herramienta, argumentos, resultado in traza:
        nombre = str(argumentos.get("nombre", ""))
        if herramienta != "buscar_cliente" or not nombre or sin_acentos(nombre) not in sin_acentos(pregunta):
            continue  # un nombre que el usuario no escribió no respalda nada
        if resultado.startswith("Error:"):
            no_encontrado = nombre
            continue
        clientes = json.loads(resultado)["clientes"]
        if len(clientes) == 1:
            ids_por_nombre.add(clientes[0]["id"])
        else:
            ambiguos = clientes

    if ids_pregunta and ids_por_nombre and not ids_pregunta & ids_por_nombre:
        return {"aclaracion": "El nombre y el ID no coinciden. ¿Cuál es el correcto?"}

    respaldados = ids_pregunta | ids_por_nombre
    if q.continuacion and s.get("anterior"):
        respaldados.add(s["anterior"])

    pedidos = [(argumentos.get("cliente_id"), resultado)
               for herramienta, argumentos, resultado in traza if herramienta == "buscar_pedidos"]
    for cliente_id, resultado in reversed(pedidos):
        if cliente_id in respaldados:
            usadas = " → ".join(herramienta for herramienta, _, _ in traza)
            return resultado_de_pedidos(q, cliente_id, resultado, prefijo=f"Usé {usadas}. ")

    if ambiguos:
        return {"aclaracion": "¿A qué cliente te referís? " + " o ".join(c["nombre"] for c in ambiguos) + "."}
    if pedidos:
        return {"aclaracion": "Necesito confirmar el cliente. Indicá el nombre completo o el ID."}
    if no_encontrado:
        return {"aclaracion": f"No encontré clientes con el nombre '{no_encontrado}'. Indicá el nombre completo o el ID."}
    return {"aclaracion": "Indicá el nombre o el ID de un cliente de la tienda."}


async def investigar_con_herramientas(s: Estado, q: Consulta, agente) -> dict:
    pedido = s["pregunta"]
    if q.continuacion and s.get("anterior"):
        pedido += f"\nCliente de la pregunta anterior: id {s['anterior']}."
    mensajes = [SystemMessage(PROMPT_HERRAMIENTAS), HumanMessage(pedido)]
    traza = await usar_herramientas(agente, mensajes)
    return revisar_traza(s, q, traza)


async def investigar(s: Estado, extractor=None, agente=None) -> dict:
    # Segunda vuelta: el supervisor pidió los artículos del último pedido.
    if s["correccion"] == "detalle":
        return await buscar_detalle(s)

    pregunta = s["pregunta"]
    # Con LLM, el modelo interpreta la pregunta y decide si está en alcance. Sin LLM, las reglas locales.
    if extractor is not None:
        q = await extractor.ainvoke([("system", PROMPT), ("human", pregunta)])
    else:
        q = consulta_local(pregunta)

    # Si el modelo se equivoca acá, el usuario recibe un aviso, nunca cifras sin validar.
    if q.fuera_de_alcance:
        return {"aclaracion": aviso_fuera_de_alcance(q.fuera_de_alcance)}

    # Con LLM, el modelo elige qué herramientas usar. Sin LLM, el código las llama en orden fijo.
    if agente is not None:
        return await investigar_con_herramientas(s, q, agente)

    cliente_id, aclaracion = await identificar_cliente(s, q)
    if aclaracion:
        return {"aclaracion": aclaracion}
    return await buscar_pedidos_del_cliente(q, cliente_id)
