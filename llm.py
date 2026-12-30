"""Crea el modelo de chat del agente a partir de las variables de entorno.

Lee:  LLM_PROVIDER, <PROVIDER>_API_KEY, <PROVIDER>_MODEL y las opcionales del .env
Deja: un ChatOpenAI o ChatAnthropic listo para bind_tools()
Lo usa graph.py. Adaptado de la pre-entrega 2 (pre-entrega-2-extraccion-entidades).

Los reintentos no los hace el SDK (max_retries=0) sino el agente, con
.with_retry(retry_if_exception_type=TRANSIENT_ERRORS): asi se reintenta solo
lo que se arregla reintentando, y cada error no se multiplica por dos.
"""

import os

import anthropic
import openai
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

PROVIDERS = ("openai", "anthropic")

DEFAULT_MAX_TOKENS = 1024
DEFAULT_TIMEOUT_S = 60  # sin timeout, los SDKs esperan hasta 10 minutos una llamada colgada

# Solo errores temporales. Un 401 (key invalida) o un 400 no se arreglan reintentando.
# Los timeouts heredan de APIConnectionError, y el 529 "overloaded" de Anthropic
# hereda de InternalServerError.
TRANSIENT_ERRORS = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.InternalServerError,
    anthropic.RateLimitError,
    anthropic.APIConnectionError,
    anthropic.InternalServerError,
)


def build_model(provider: str | None = None) -> BaseChatModel:
    """Crea el modelo de `provider` (o de LLM_PROVIDER, por defecto openai)."""
    provider = provider or os.getenv("LLM_PROVIDER", "openai")
    if provider not in PROVIDERS:
        raise ValueError(f"Proveedor '{provider}' desconocido. Opciones: {', '.join(PROVIDERS)}")

    prefix = provider.upper()
    api_key = os.getenv(f"{prefix}_API_KEY")
    model = os.getenv(f"{prefix}_MODEL")
    if not api_key or not model:
        raise ValueError(f"Defini {prefix}_API_KEY y {prefix}_MODEL en el archivo .env")

    params = {
        "model": model,
        "api_key": api_key,
        "max_tokens": int(os.getenv("LLM_MAX_TOKENS", DEFAULT_MAX_TOKENS)),
        "timeout": float(os.getenv("LLM_TIMEOUT", DEFAULT_TIMEOUT_S)),
        "max_retries": 0,
    }

    temperature = os.getenv("LLM_TEMPERATURE")
    if temperature:
        params["temperature"] = float(temperature)

    base_url = os.getenv(f"{prefix}_BASE_URL")
    if base_url:
        params["base_url"] = base_url
        if provider == "openai":
            # ChatOpenAI manda "max_completion_tokens"; las APIs compatibles como
            # DeepSeek solo leen "max_tokens" y, si no lo reciben, ignoran el limite.
            params["extra_body"] = {"max_tokens": params["max_tokens"]}

    model_class = ChatAnthropic if provider == "anthropic" else ChatOpenAI
    return model_class(**params)
