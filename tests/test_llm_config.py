"""Provider configuration: which env vars are read, and which mistakes are caught up front.

`llm` reads MODEL and LLM_REASONING at import, so each test reloads it under its own
environment and restores the original module state afterwards.
"""
import importlib

import pytest

from agent import llm, store

_VARS = ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "LLM_REASONING",
         "LLMOD_API_KEY", "LLMOD_BASE_URL", "LLMOD_MODEL")
AZURE = "https://atlas-res.openai.azure.com/openai/v1"


@pytest.fixture
def fresh_llm(monkeypatch):
    """Reload llm under a clean environment built from keyword arguments."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)

    def _load(**env):
        for v in _VARS:
            monkeypatch.delenv(v, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        return importlib.reload(llm)
    yield _load
    monkeypatch.undo()
    importlib.reload(llm)


def test_llm_vars_configure_an_azure_v1_endpoint(fresh_llm):
    m = fresh_llm(LLM_API_KEY="k", LLM_BASE_URL=AZURE + "/", LLM_MODEL="atlas-mini")
    assert m._require_config() == ("k", AZURE + "/")
    assert m.MODEL == "atlas-mini"


def test_legacy_llmod_vars_still_work(fresh_llm):
    m = fresh_llm(LLMOD_API_KEY="old", LLMOD_BASE_URL="https://api.llmod.ai/v1",
                  LLMOD_MODEL="NBUECSE-gpt-5-mini")
    assert m._require_config() == ("old", "https://api.llmod.ai/v1")
    assert m.MODEL == "NBUECSE-gpt-5-mini"


def test_new_names_win_over_legacy_names(fresh_llm):
    m = fresh_llm(LLM_API_KEY="new", LLMOD_API_KEY="old", LLM_BASE_URL=AZURE,
                  LLM_MODEL="d", LLMOD_MODEL="legacy")
    assert m._require_config()[0] == "new"
    assert m.MODEL == "d"


@pytest.mark.parametrize("missing, message", [
    ("LLM_API_KEY", "LLM_API_KEY"), ("LLM_BASE_URL", "LLM_BASE_URL"), ("LLM_MODEL", "LLM_MODEL")])
def test_each_required_setting_is_named_when_missing(fresh_llm, missing, message):
    env = {"LLM_API_KEY": "k", "LLM_BASE_URL": AZURE, "LLM_MODEL": "d"}
    env.pop(missing)
    m = fresh_llm(**env)
    with pytest.raises(m.ConfigError, match=message):
        m._require_config()


@pytest.mark.parametrize("url", [
    # The portal's "Target URI": the pre-v1 path, with a deployment and an api-version.
    ("https://atlas-res.openai.azure.com/openai/deployments/atlas/chat/completions"
     "?api-version=2025-01-01-preview"),
    "https://atlas-res.openai.azure.com/",                       # the bare endpoint
    "https://atlas-res.openai.azure.com/openai/v1?api-version=preview",
    "https://atlas-res.cognitiveservices.azure.com/openai",
])
def test_azure_urls_off_the_v1_path_are_rejected_up_front(fresh_llm, url):
    m = fresh_llm(LLM_API_KEY="k", LLM_BASE_URL=url, LLM_MODEL="d")
    with pytest.raises(m.ConfigError, match="/openai/v1"):
        m._require_config()


def test_the_foundry_hostname_is_accepted(fresh_llm):
    m = fresh_llm(LLM_API_KEY="k", LLM_MODEL="d",
                  LLM_BASE_URL="https://atlas.services.ai.azure.com/openai/v1/")
    assert m._require_config()[1].endswith("/openai/v1/")


@pytest.mark.parametrize("mode, model, expected", [
    ("auto", "gpt-5-mini", True),
    ("auto", "atlas-mini", False),      # the name says nothing, so the guess is "chat model"
    ("true", "atlas-mini", True),       # ...which is why the override exists
    ("false", "gpt-5-chat", False),
])
def test_reasoning_override_decides_the_request_parameters(fresh_llm, mode, model, expected):
    m = fresh_llm(LLM_API_KEY="k", LLM_BASE_URL=AZURE, LLM_MODEL=model, LLM_REASONING=mode)
    params = m._completion_params([{"role": "user", "content": "hi"}], 0.3, 100)
    assert ("max_completion_tokens" in params) is expected
    assert ("temperature" in params) is (not expected)
    assert params["model"] == model


def test_an_unknown_reasoning_value_is_a_config_error(fresh_llm):
    m = fresh_llm(LLM_API_KEY="k", LLM_BASE_URL=AZURE, LLM_MODEL="d", LLM_REASONING="maybe")
    with pytest.raises(m.ConfigError, match="LLM_REASONING"):
        m._require_config()


@pytest.mark.parametrize("key, bearer", [
    ("eyJhbGciOiJIUzI1NiJ9.legacy.jwt", True),
    ("sb_secret_abc123", False),
])
def test_supabase_bearer_header_only_for_jwt_keys(monkeypatch, key, bearer):
    """A new sb_secret_ key sent as a Bearer token is rejected as an invalid JWT."""
    monkeypatch.setattr(store, "KEY", key)
    h = store._headers()
    assert h["apikey"] == key
    assert ("Authorization" in h) is bearer
