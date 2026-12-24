"""Prueba el formato real del SDK contra un transporte HTTP simulado, sin salida a internet."""
import json
import httpx
import pytest
from langchain_openai import ChatOpenAI

from graph import construir, entrada


@pytest.mark.asyncio
async def test_salida_estructurada_del_proveedor():
    respuestas = iter([
        # El supervisor decide al inicio y al cierre. Los especialistas, cuando les toca.
        ("Decision", {"siguiente": "investigador", "razon": "Hay que buscar al cliente."}),
        ("Consulta", {"nombre": "Ana López", "cliente_id": None, "continuacion": False, "producto": False,
                      "fuera_de_alcance": None}),
        # El investigador pide las herramientas con tool calling nativo.
        ("herramientas", [("buscar_cliente", {"nombre": "Ana López"})]),
        ("herramientas", [("buscar_pedidos", {"cliente_id": 102})]),
        ("herramientas", "Ya tengo los pedidos."),
        ("PlanAnalisis", {"operacion": "resumen"}),
        ("Decision", {"siguiente": "finalizar", "razon": "El informe validado responde la pregunta."}),
    ])
    llamados = []

    def mensaje(nombre, contenido):
        """Respuesta en el formato de la API: JSON estructurado, tool_calls o texto."""
        if nombre != "herramientas":
            return {"role": "assistant", "content": json.dumps(contenido)}, "stop"
        if isinstance(contenido, str):
            return {"role": "assistant", "content": contenido}, "stop"
        llamadas = [{"id": f"llamada-{len(llamados)}-{i}", "type": "function",
                     "function": {"name": herramienta, "arguments": json.dumps(argumentos)}}
                    for i, (herramienta, argumentos) in enumerate(contenido)]
        return {"role": "assistant", "content": None, "tool_calls": llamadas}, "tool_calls"

    def responder(request):
        cuerpo = json.loads(request.content)
        nombre, contenido = next(respuestas)
        if nombre == "herramientas":
            assert {h["function"]["name"] for h in cuerpo["tools"]} == {"buscar_cliente", "buscar_pedidos"}
        else:
            assert cuerpo["response_format"]["json_schema"]["name"] == nombre
        llamados.append(nombre)
        contenido_mensaje, fin = mensaje(nombre, contenido)
        return httpx.Response(200, json={
            "id": "prueba", "object": "chat.completion", "created": 1, "model": cuerpo["model"],
            "choices": [{"index": 0, "finish_reason": fin, "message": contenido_mensaje}],
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(responder)) as http:
        modelo = ChatOpenAI(model="gpt-4.1-mini", api_key="simulada", http_async_client=http,
                            base_url="https://ejemplo.invalid/v1", max_retries=0)
        resultado = await construir(modelo).ainvoke(entrada("Informe de Ana López"))
    assert llamados == ["Decision", "Consulta", "herramientas", "herramientas", "herramientas",
                        "PlanAnalisis", "Decision"]
    assert resultado["validado"] and resultado["analisis"]["total"] == 14500
