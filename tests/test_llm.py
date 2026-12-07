"""Tests de build_model(): elige el proveedor y lo configura desde las variables de entorno.
No llaman a ninguna API: solo revisan como queda armado el modelo.

    python -m pytest
"""

import anthropic
import openai
import pytest
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from llm import TRANSIENT_ERRORS, build_model

ENV_VARS = [
    "LLM_PROVIDER",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "OPENAI_BASE_URL",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_MODEL",
    "ANTHROPIC_BASE_URL",
    "LLM_MAX_TOKENS",
    "LLM_TIMEOUT",
    "LLM_TEMPERATURE",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Cada test arranca sin variables de LLM, aunque la maquina tenga un .env cargado."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def openai_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")


@pytest.fixture
def anthropic_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-test")


def test_sin_llm_provider_usa_openai(openai_env):
    model = build_model()

    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "gpt-test"


def test_llm_provider_anthropic_crea_chat_anthropic(monkeypatch, anthropic_env):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")

    model = build_model()

    assert isinstance(model, ChatAnthropic)
    assert model.model == "claude-test"


def test_el_argumento_provider_gana_sobre_la_variable(monkeypatch, anthropic_env):
    monkeypatch.setenv("LLM_PROVIDER", "openai")

    assert isinstance(build_model("anthropic"), ChatAnthropic)


def test_proveedor_desconocido_corta_con_error_claro():
    with pytest.raises(ValueError, match="openai, anthropic"):
        build_model("gemini")


def test_falta_la_key_corta_diciendo_que_variable_definir(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_model("openai")


def test_timeout_y_max_tokens_salen_del_entorno(monkeypatch, openai_env):
    monkeypatch.setenv("LLM_TIMEOUT", "15")
    monkeypatch.setenv("LLM_MAX_TOKENS", "300")

    model = build_model("openai")

    assert model.request_timeout == 15
    assert model.max_tokens == 300


def test_el_sdk_no_reintenta_por_su_cuenta(openai_env, anthropic_env):
    """Los reintentos los maneja el agente con .with_retry(); si el SDK tambien
    reintentara, cada error se multiplicaria."""
    assert build_model("openai").max_retries == 0
    assert build_model("anthropic").max_retries == 0


def test_con_base_url_manda_max_tokens_en_el_body(monkeypatch, openai_env):
    """DeepSeek ignora max_completion_tokens (lo que manda ChatOpenAI) y solo lee max_tokens."""
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("LLM_MAX_TOKENS", "500")

    model = build_model("openai")

    assert model.openai_api_base == "https://api.deepseek.com"
    assert model.extra_body == {"max_tokens": 500}


def test_solo_los_errores_transitorios_se_reintentan():
    assert openai.RateLimitError in TRANSIENT_ERRORS
    assert openai.APIConnectionError in TRANSIENT_ERRORS
    assert anthropic.InternalServerError in TRANSIENT_ERRORS
    # Una key invalida o un request mal armado no se arreglan reintentando.
    assert openai.AuthenticationError not in TRANSIENT_ERRORS
    assert openai.BadRequestError not in TRANSIENT_ERRORS
    assert anthropic.AuthenticationError not in TRANSIENT_ERRORS
