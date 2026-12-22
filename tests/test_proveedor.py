"""Prueba el formato real del SDK contra un transporte HTTP simulado, sin salida a internet."""
import json
import httpx
import pytest
from langchain_openai import ChatOpenAI

from graph import construir, entrada


@pytest.mark.asyncio
async def test_salida_estructurada_del_proveedor():
    respuestas = iter([
        ("Decision", {"siguiente": "investigador"}),
        ("Consulta", {"nombre": "Ana López", "cliente_id": None, "continuacion": False, "producto": False}),
        ("Decision", {"siguiente": "analista"}),
        ("PlanAnalisis", {"operacion": "resumen"}),
        ("Decision", {"siguiente": "validar"}),
        ("Decision", {"siguiente": "finalizar"}),
    ])
    llamados = []

    def responder(request):
        cuerpo = json.loads(request.content)
        nombre, contenido = next(respuestas)
        assert cuerpo["response_format"]["json_schema"]["name"] == nombre
        llamados.append(nombre)
        return httpx.Response(200, json={
            "id": "prueba", "object": "chat.completion", "created": 1, "model": cuerpo["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": json.dumps(contenido)}}],
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(responder)) as http:
        modelo = ChatOpenAI(model="gpt-4.1-mini", api_key="simulada", http_async_client=http,
                            base_url="https://ejemplo.invalid/v1", max_retries=0)
        resultado = await construir(modelo).ainvoke(entrada("Informe de Ana López"))
    assert llamados == ["Decision", "Consulta", "Decision", "PlanAnalisis", "Decision", "Decision"]
    assert resultado["validado"] and resultado["analisis"]["total"] == 14500
